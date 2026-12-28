package com.huateng.gateway.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.huateng.gateway.api.dto.ChatCompletionRequest;
import com.huateng.gateway.config.ChatModelRegistry;
import com.huateng.gateway.config.GatewayProperties;
import com.huateng.gateway.config.GatewayProperties.ModelConfig;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;

/** 网关编排：按模型路由候选、故障切换、SSE 帧编码、用量汇总。 */
@Service
public class GatewayService {

    private final ModelRouter router;
    private final ChatModelRegistry registry;
    private final UsageMeter meter;
    private final AnswerCache cache;
    private final GatewayProperties properties;
    private final ObjectMapper mapper = new ObjectMapper();

    public GatewayService(ModelRouter router, ChatModelRegistry registry,
                          UsageMeter meter, AnswerCache cache, GatewayProperties properties) {
        this.router = router;
        this.registry = registry;
        this.meter = meter;
        this.cache = cache;
        this.properties = properties;
    }

    /** 非流式调用：主模型不可用时按备用链切换，最后一个模型才做降级/兜底。 */
    public Map<String, Object> complete(ChatCompletionRequest dto) {
        ChatRequest request = dto.toChatRequest();
        List<ModelConfig> targets = router.candidates(request.model());
        for (int index = 0; index < targets.size(); index++) {
            ModelConfig target = targets.get(index);
            boolean last = index == targets.size() - 1;
            try {
                AgentResult result = loop(target, request, last)
                        .run(withModel(request, target.model()));
                return completionPayload(dto.model(), result);
            } catch (GatewayException e) {
                if (last || !e.retryable()) {
                    throw e;
                }
            }
        }
        throw new GatewayException(503, "upstream_unavailable", "所有候选模型均不可用", true);
    }

    /** 流式调用：编码成 OpenAI 兼容 SSE 帧；只在尚未吐出内容时切换备用模型。 */
    public Flux<ServerSentEvent<String>> sse(ChatCompletionRequest dto) {
        ChatRequest request = dto.toChatRequest();
        String publicModel = dto.model();
        return Flux.defer(() -> streamWithFailover(request, publicModel,
                        router.candidates(request.model()), 0, new AtomicBoolean(false)))
                .map(chunk -> ServerSentEvent.builder(toJson(chunkFrame(publicModel, chunk))).build())
                .concatWith(Flux.just(ServerSentEvent.builder("[DONE]").build()))
                .onErrorResume(error -> {
                    GatewayException mapped = AgentLoop.mapError(error);
                    // 流已经开始，只能用错误帧告知客户端，不能改 HTTP 状态码。
                    return Flux.just(ServerSentEvent.builder(toJson(Map.of("error", errorBody(mapped)))).build());
                });
    }

    private Flux<StreamChunk> streamWithFailover(ChatRequest request, String publicModel,
                                                 List<ModelConfig> targets, int index, AtomicBoolean emitted) {
        ModelConfig target = targets.get(index);
        boolean last = index == targets.size() - 1;
        return loop(target, request, last)
                .stream(withModel(request, target.model()))
                .doOnNext(chunk -> emitted.set(true))
                .onErrorResume(error -> {
                    GatewayException mapped = AgentLoop.mapError(error);
                    if (emitted.get() || last || !mapped.retryable()) {
                        return Flux.error(mapped);
                    }
                    return streamWithFailover(request, publicModel, targets, index + 1, emitted);
                });
    }

    private AgentLoop loop(ModelConfig target, ChatRequest request, boolean fallbackEnabled) {
        return new AgentLoop(registry.get(target.provider()), meter, cache,
                properties.maxSteps(), properties.timeout(), fallbackEnabled);
    }

    private static ChatRequest withModel(ChatRequest request, String upstreamModel) {
        return new ChatRequest(upstreamModel, request.messages(), request.stream(),
                request.temperature(), request.maxTokens(), request.responseSchema());
    }

    /** OpenAI 兼容的流式帧：content → delta.content，finish → finish_reason，usage → 纯用量帧。 */
    private Map<String, Object> chunkFrame(String publicModel, StreamChunk chunk) {
        Map<String, Object> frame = new LinkedHashMap<>();
        frame.put("id", "chatcmpl-" + UUID.randomUUID().toString().replace("-", "").substring(0, 24));
        frame.put("object", "chat.completion.chunk");
        frame.put("created", Instant.now().getEpochSecond());
        frame.put("model", publicModel);
        switch (chunk.kind()) {
            case "content" -> {
                Map<String, Object> choice = new LinkedHashMap<>();
                choice.put("index", 0);
                choice.put("delta", Map.of("content", chunk.data()));
                choice.put("finish_reason", null);
                frame.put("choices", List.of(choice));
            }
            case "finish" -> frame.put("choices", List.of(Map.of(
                    "index", 0, "delta", Map.of(), "finish_reason", chunk.data())));
            case "usage" -> {
                Usage usage = (Usage) chunk.data();
                frame.put("choices", List.of());
                frame.put("usage", Map.of(
                        "prompt_tokens", usage.promptTokens(),
                        "completion_tokens", usage.completionTokens(),
                        "total_tokens", usage.totalTokens()));
            }
            default -> frame.put("choices", List.of());
        }
        return frame;
    }

    private Map<String, Object> completionPayload(String publicModel, AgentResult result) {
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("id", "chatcmpl-" + UUID.randomUUID().toString().replace("-", "").substring(0, 24));
        payload.put("object", "chat.completion");
        payload.put("created", Instant.now().getEpochSecond());
        payload.put("model", publicModel);
        payload.put("choices", List.of(Map.of(
                "index", 0,
                "message", Map.of("role", "assistant", "content", result.content()),
                "finish_reason", "stop")));
        if (result.usage() != null) {
            payload.put("usage", Map.of(
                    "prompt_tokens", result.usage().promptTokens(),
                    "completion_tokens", result.usage().completionTokens(),
                    "total_tokens", result.usage().totalTokens()));
        }
        payload.put("degraded", result.degraded());
        return payload;
    }

    public Map<String, Object> usage() {
        return meter.snapshot();
    }

    static Map<String, Object> errorBody(GatewayException error) {
        return Map.of(
                "message", error.getMessage(),
                "type", error.code(),
                "code", error.code(),
                "requires_authorization", error.authRequired());
    }

    private String toJson(Object value) {
        try {
            return mapper.writeValueAsString(value);
        } catch (Exception e) {
            throw new IllegalStateException("JSON 序列化失败", e);
        }
    }
}

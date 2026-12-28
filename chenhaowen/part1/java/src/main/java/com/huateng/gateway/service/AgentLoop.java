package com.huateng.gateway.service;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.ollama.OllamaChatModel;
import org.springframework.ai.ollama.api.OllamaChatOptions;
import org.springframework.ai.openai.OpenAiChatOptions;
import org.springframework.ai.retry.NonTransientAiException;
import org.springframework.ai.retry.TransientAiException;
import reactor.core.publisher.Flux;

/**
 * Agent 主循环：与 Python 版 AgentLoop 对应。
 * - 模型无响应（超时/限流重试后仍失败、空回复、轮数耗尽）时先降级回放，再退兜底文案；
 * - 结构化输出校验失败时回填错误让模型修复，最多 maxRepairs 次；
 * - 网络超时、限流按指数退避重试；
 * - 权限不足立即抛出，不重试不兜底；
 * - fallbackEnabled=false 时不兜底，抛可重试错误交给网关切换备用模型。
 *
 * 工具调用循环由 Spring AI 的 ToolCallingManager 负责，本类聚焦失败处理与输出治理。
 */
public class AgentLoop {

    public static final String FALLBACK_MESSAGE = "当前正在思考中，请稍等。。。";

    /** 校验失败后回传给模型的修复指令。 */
    public static final String REPAIR_PROMPT = """
            上一次输出未通过结构校验，请修正后重新返回完整 JSON，不要解释或补充其他内容。
            校验错误：
            %s""";

    private final ChatModel chatModel;
    private final UsageMeter meter;
    private final AnswerCache cache;
    private final int maxSteps;
    private final Duration callTimeout;
    private final boolean fallbackEnabled;

    private final int retries = 1;
    private final int maxRepairs = 2;
    private final long retryBackoffMillis = 500;
    private final long maxBackoffMillis = 8000;

    public AgentLoop(ChatModel chatModel, UsageMeter meter, AnswerCache cache,
                     int maxSteps, Duration callTimeout, boolean fallbackEnabled) {
        this.chatModel = chatModel;
        this.meter = meter;
        this.cache = cache;
        this.maxSteps = maxSteps;
        this.callTimeout = callTimeout;
        this.fallbackEnabled = fallbackEnabled;
    }

    /** 非流式执行：返回最终回答，无响应时返回兜底文案。 */
    public AgentResult run(ChatRequest request) {
        List<Message> messages = toMessages(request.messages());
        Usage total = null;
        int repairs = 0;
        for (int step = 1; step <= maxSteps; step++) {
            ChatResponse response;
            try {
                response = callWithRetry(request.model(), messages, request);
            } catch (GatewayException e) {
                if (!e.retryable()) {
                    throw e; // 权限不足、参数错误等交给上层处理。
                }
                return unavailable(request, step, total);
            }
            Usage usage = usageOf(response);
            if (usage != null) {
                meter.add(request.model(), usage);
                total = total == null ? usage : total.plus(usage);
            }
            String content = textOf(response);
            if (content == null || content.isBlank()) {
                return unavailable(request, step, total);
            }
            List<String> errors = validate(request, content);
            if (errors.isEmpty()) {
                remember(request, content);
                return new AgentResult(content, step, false, false, total);
            }
            if (repairs >= maxRepairs) {
                AgentResult degraded = degrade(request, step, total);
                if (degraded != null) {
                    return degraded;
                }
                throw new GatewayException(422, "invalid_model_output",
                        "模型输出不符合约定结构：" + String.join("；", errors));
            }
            // 字段缺失/类型错误/组合冲突：把不合格输出和校验错误回填，让模型修复。
            repairs++;
            messages.add(new AssistantMessage(content));
            messages.add(new UserMessage(REPAIR_PROMPT.formatted(
                    String.join("\n", errors.stream().map(e -> "- " + e).toList()))));
        }
        return unavailable(request, maxSteps, total);
    }

    /** 流式执行：逐块转发增量；校验模式下先缓存正文，通过后才下发。 */
    public Flux<StreamChunk> stream(ChatRequest request) {
        return Flux.defer(() -> {
            Prompt prompt = new Prompt(toMessages(request.messages()), options(request.model(), request));
            AtomicReference<Usage> total = new AtomicReference<>();
            Flux<ChatResponse> upstream = chatModel.stream(prompt).timeout(callTimeout);

            if (request.responseSchema() != null) {
                return structuredStream(request, prompt, upstream, total);
            }
            return upstream
                    .doOnNext(response -> accumulate(request.model(), response, total))
                    .concatMap(response -> {
                        String text = textOf(response);
                        return text == null || text.isEmpty()
                                ? Flux.empty() : Flux.just(StreamChunk.content(text));
                    })
                    .concatWith(Flux.defer(() -> tailChunks(total.get())))
                    .onErrorResume(error -> streamFallback(request, error, total.get()));
        });
    }

    /** 校验模式：攒齐正文再校验，不合格则修复重试，只下发合格内容。 */
    private Flux<StreamChunk> structuredStream(ChatRequest request, Prompt prompt,
                                               Flux<ChatResponse> upstream, AtomicReference<Usage> total) {
        return upstream
                .doOnNext(response -> accumulate(request.model(), response, total))
                .collectList()
                .flatMapMany(responses -> {
                    StringBuilder text = new StringBuilder();
                    responses.forEach(response -> {
                        String part = textOf(response);
                        if (part != null) {
                            text.append(part);
                        }
                    });
                    String content = text.toString();
                    List<String> errors = validate(request, content);
                    if (errors.isEmpty()) {
                        remember(request, content);
                        return Flux.just(StreamChunk.content(content))
                                .concatWith(tailChunks(total.get()));
                    }
                    AgentResult degraded = degrade(request, 0, total.get());
                    if (degraded != null) {
                        return Flux.just(StreamChunk.content(degraded.content()), StreamChunk.finish("stop"));
                    }
                    return Flux.error(new GatewayException(422, "invalid_model_output",
                            "模型输出不符合约定结构：" + String.join("；", errors)));
                })
                .onErrorResume(error -> streamFallback(request, error, total.get()));
    }

    /** 重试后的流式失败：降级回放或兜底；fallbackEnabled=false 时直接抛给网关切换模型。 */
    private Flux<StreamChunk> streamFallback(ChatRequest request, Throwable error, Usage total) {
        GatewayException mapped = mapError(error);
        if (!mapped.retryable() || !fallbackEnabled) {
            return Flux.error(mapped);
        }
        AgentResult degraded = degrade(request, 0, total);
        if (degraded != null) {
            return Flux.just(StreamChunk.content(degraded.content()), StreamChunk.finish("stop"));
        }
        return Flux.just(StreamChunk.content(FALLBACK_MESSAGE), StreamChunk.finish("stop"));
    }

    private Flux<StreamChunk> tailChunks(Usage total) {
        return total == null
                ? Flux.just(StreamChunk.finish("stop"))
                : Flux.just(StreamChunk.finish("stop"), StreamChunk.usage(total));
    }

    private void accumulate(String model, ChatResponse response, AtomicReference<Usage> total) {
        Usage usage = usageOf(response);
        if (usage != null) {
            meter.add(model, usage);
            total.updateAndGet(old -> old == null ? usage : old.plus(usage));
        }
    }

    /** 带退避重试的非流式调用；超时与限流在重试耗尽后统一抛出。 */
    private ChatResponse callWithRetry(String model, List<Message> messages, ChatRequest request) {
        GatewayException last = null;
        for (int attempt = 0; attempt <= retries; attempt++) {
            try {
                return chatModel.call(new Prompt(messages, options(model, request)));
            } catch (RuntimeException e) {
                GatewayException mapped = mapError(e);
                if (!mapped.retryable()) {
                    throw mapped;
                }
                last = mapped;
            }
            if (attempt < retries) {
                try {
                    Thread.sleep(Math.min(retryBackoffMillis * (1L << attempt), maxBackoffMillis));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new GatewayException(503, "interrupted", "调用被中断", true);
                }
            }
        }
        throw last;
    }

    /** 把 Spring AI / 网络异常映射成统一错误，决定后续处理策略。 */
    static GatewayException mapError(Throwable error) {
        if (error instanceof GatewayException gatewayError) {
            return gatewayError;
        }
        String message = error.getMessage() == null ? "" : error.getMessage();
        if (error instanceof NonTransientAiException) {
            if (message.contains("401") || message.contains("403")) {
                return new GatewayException(403, "permission_denied",
                        "上游鉴权失败，请重新授权或检查密钥", false, null, true);
            }
            return new GatewayException(502, "upstream_error", "上游错误: " + message);
        }
        if (error instanceof TransientAiException || error.getCause() instanceof java.io.IOException
                || message.contains("timeout") || message.contains("Timed out")) {
            if (message.contains("429")) {
                return new GatewayException(429, "upstream_rate_limited", "上游限流", true);
            }
            return new GatewayException(503, "upstream_unavailable", "上游不可用: " + message, true);
        }
        return new GatewayException(500, "internal_error", "内部错误: " + message);
    }

    private AgentResult unavailable(ChatRequest request, int step, Usage total) {
        if (!fallbackEnabled) {
            throw new GatewayException(503, "upstream_unavailable", "模型不可用", true);
        }
        AgentResult degraded = degrade(request, step, total);
        if (degraded != null) {
            return degraded;
        }
        return new AgentResult(FALLBACK_MESSAGE, step, true, false, total);
    }

    /** 回放同一问题近期成功生成的只读答案；无安全结果时返回 null。 */
    private AgentResult degrade(ChatRequest request, int step, Usage total) {
        AnswerCache.FallbackDecision decision = cache.decide(AnswerCache.taskKey(request.messages()));
        if (decision.decision() == null) {
            return null;
        }
        return new AgentResult(decision.decision().answer(), step, false, true, total);
    }

    /** 成功生成答案后写入缓存，供后续失败时降级回放。 */
    private void remember(ChatRequest request, String answer) {
        if (answer != null && !answer.isBlank()) {
            cache.put(AnswerCache.taskKey(request.messages()), answer, request.model());
        }
    }

    private List<String> validate(ChatRequest request, String content) {
        return request.responseSchema() != null ? StructuredOutput.validate(content) : List.of();
    }

    private ChatOptions options(String model, ChatRequest request) {
        if (chatModel instanceof OllamaChatModel) {
            return OllamaChatOptions.builder().model(model).temperature(request.temperature()).build();
        }
        return OpenAiChatOptions.builder().model(model).temperature(request.temperature()).build();
    }

    private static String textOf(ChatResponse response) {
        return response.getResult() == null ? null : response.getResult().getOutput().getText();
    }

    private static Usage usageOf(ChatResponse response) {
        var metadata = response.getMetadata();
        if (metadata == null || metadata.getUsage() == null) {
            return null;
        }
        var usage = metadata.getUsage();
        Integer prompt = usage.getPromptTokens();
        Integer completion = usage.getCompletionTokens();
        if (prompt == null || completion == null) {
            return null;
        }
        return new Usage(prompt, completion);
    }

    static List<Message> toMessages(List<java.util.Map<String, String>> messages) {
        List<Message> result = new ArrayList<>();
        for (var message : messages) {
            String role = message.getOrDefault("role", "user");
            String content = message.getOrDefault("content", "");
            switch (role) {
                case "system" -> result.add(new SystemMessage(content));
                case "assistant" -> result.add(new AssistantMessage(content));
                default -> result.add(new UserMessage(content));
            }
        }
        return result;
    }
}

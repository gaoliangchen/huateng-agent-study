package com.huateng.gateway.api;

import com.huateng.gateway.api.dto.ChatCompletionRequest;
import com.huateng.gateway.service.GatewayService;
import java.util.Map;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Schedulers;

/** 对外 HTTP 接口：OpenAI 兼容的 Chat Completions，默认以 SSE 流式返回。 */
@RestController
public class GatewayController {

    private final GatewayService gateway;

    public GatewayController(GatewayService gateway) {
        this.gateway = gateway;
    }

    @PostMapping("/v1/chat/completions")
    public Object chatCompletions(@RequestBody ChatCompletionRequest request) {
        if (request.isStream()) {
            return ResponseEntity.ok()
                    .contentType(MediaType.TEXT_EVENT_STREAM)
                    // 防止 Nginx 等中间层把内容攒起来一次性发
                    .header("X-Accel-Buffering", "no")
                    .body(gateway.sse(request));
        }
        // 非流式的阻塞调用放到弹性线程池，避免占用事件循环
        return Mono.fromCallable(() -> gateway.complete(request))
                .subscribeOn(Schedulers.boundedElastic());
    }

    @GetMapping("/v1/usage")
    public Map<String, Object> usage() {
        return gateway.usage();
    }

    @GetMapping("/health")
    public Map<String, String> health() {
        return Map.of("status", "ok");
    }
}

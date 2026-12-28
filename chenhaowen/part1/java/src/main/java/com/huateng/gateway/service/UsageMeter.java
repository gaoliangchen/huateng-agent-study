package com.huateng.gateway.service;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.springframework.stereotype.Component;

/** 按模型累计 Token 用量；进程内存，重启清零（多实例需换 Redis）。 */
@Component
public class UsageMeter {

    /** 单个模型的累计用量。 */
    public record ModelUsage(String model, long promptTokens, long completionTokens, long requests) {
        public long totalTokens() {
            return promptTokens + completionTokens;
        }
    }

    private final Map<String, long[]> counters = new ConcurrentHashMap<>();

    public void add(String model, Usage usage) {
        if (usage == null) {
            return; // 上游没给精确用量时不计数，避免污染统计。
        }
        // long[0]=prompt long[1]=completion long[2]=requests
        counters.compute(model, (key, value) -> {
            long[] c = value == null ? new long[3] : value;
            c[0] += usage.promptTokens();
            c[1] += usage.completionTokens();
            c[2] += 1;
            return c;
        });
    }

    public Map<String, Object> snapshot() {
        Map<String, ModelUsage> models = new java.util.LinkedHashMap<>();
        long totalTokens = 0;
        long totalRequests = 0;
        for (Map.Entry<String, long[]> entry : counters.entrySet()) {
            long[] c = entry.getValue();
            models.put(entry.getKey(), new ModelUsage(entry.getKey(), c[0], c[1], c[2]));
            totalTokens += c[0] + c[1];
            totalRequests += c[2];
        }
        return Map.of("models", models, "total_tokens", totalTokens, "total_requests", totalRequests);
    }

    public void reset() {
        counters.clear();
    }
}

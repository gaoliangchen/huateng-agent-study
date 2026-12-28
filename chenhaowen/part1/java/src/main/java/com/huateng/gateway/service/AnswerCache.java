package com.huateng.gateway.service;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.springframework.stereotype.Component;

/**
 * 模型响应失败时的降级：回退到同一问题近期成功生成的只读答案。
 * 安全使用缓存答案需要同时满足：任务键一致、协议版本一致、仍在有效期内。
 * 任一不满足则 decision = null，由调用方走既有的兜底逻辑。
 */
@Component
public class AnswerCache {

    /** 当前答案协议版本；输出结构变更时应递增，旧缓存随之失效。 */
    public static final int PROTOCOL_VERSION = 1;
    private static final long DEFAULT_TTL_SECONDS = 300;
    private static final int MAX_ENTRIES = 256;

    /** 只读的缓存答案；record 天然不可变。 */
    public record CachedAnswer(String taskKey, int protocolVersion, String answer,
                               String model, Instant createdAt, Instant expiresAt) {
        public boolean isExpired(Instant now) {
            return !now.isBefore(expiresAt);
        }
    }

    /** 降级决策；decision 为 null 表示没有可安全使用的结果。 */
    public record FallbackDecision(CachedAnswer decision, String reason) {
    }

    private final Map<String, CachedAnswer> entries = new ConcurrentHashMap<>();
    private final long ttlSeconds;

    public AnswerCache() {
        this(DEFAULT_TTL_SECONDS);
    }

    public AnswerCache(long ttlSeconds) {
        this.ttlSeconds = ttlSeconds;
    }

    public CachedAnswer put(String key, String answer, String model) {
        return put(key, answer, model, Instant.now());
    }

    CachedAnswer put(String key, String answer, String model, Instant now) {
        CachedAnswer cached = new CachedAnswer(key, PROTOCOL_VERSION, answer, model,
                now, now.plusSeconds(ttlSeconds));
        entries.put(key, cached);
        prune(now);
        return cached;
    }

    /** 依次检查任务键、协议版本、有效期，返回可安全回放的答案。 */
    public FallbackDecision decide(String key) {
        return decide(key, Instant.now());
    }

    FallbackDecision decide(String key, Instant now) {
        CachedAnswer cached = entries.get(key);
        if (cached == null) {
            return new FallbackDecision(null, "未命中任务键");
        }
        if (cached.protocolVersion() != PROTOCOL_VERSION) {
            return new FallbackDecision(null, "协议版本不一致");
        }
        if (cached.isExpired(now)) {
            entries.remove(key);
            return new FallbackDecision(null, "缓存答案已过期");
        }
        return new FallbackDecision(cached, "命中近期成功答案");
    }

    public void clear() {
        entries.clear();
    }

    private void prune(Instant now) {
        entries.values().removeIf(cached -> cached.isExpired(now));
        if (entries.size() > MAX_ENTRIES) {
            entries.values().stream()
                    .sorted(java.util.Comparator.comparing(CachedAnswer::createdAt))
                    .limit(entries.size() - MAX_ENTRIES)
                    .map(CachedAnswer::taskKey)
                    .toList()
                    .forEach(entries.keySet()::remove);
        }
    }

    /** 把问题（消息序列）归一化后取 SHA-256，作为任务键。 */
    public static String taskKey(List<Map<String, String>> messages) {
        try {
            String canonical = new ObjectMapper().writeValueAsString(messages);
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hash = digest.digest(canonical.getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder(hash.length * 2);
            for (byte b : hash) {
                hex.append(Character.forDigit((b >> 4) & 0xF, 16)).append(Character.forDigit(b & 0xF, 16));
            }
            return hex.toString();
        } catch (JsonProcessingException | NoSuchAlgorithmException e) {
            throw new IllegalStateException("无法计算任务键", e);
        }
    }
}

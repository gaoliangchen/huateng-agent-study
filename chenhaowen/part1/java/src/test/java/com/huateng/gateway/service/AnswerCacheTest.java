package com.huateng.gateway.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class AnswerCacheTest {

    private static final List<Map<String, String>> MESSAGES =
            List.of(Map.of("role", "user", "content", "网关配置在哪"));

    @Test
    void hitWhenTaskKeyProtocolAndTtlAllMatch() {
        AnswerCache cache = new AnswerCache();
        String key = AnswerCache.taskKey(MESSAGES);
        cache.put(key, "答案A", "m1");
        AnswerCache.FallbackDecision decision = cache.decide(key);
        assertEquals("答案A", decision.decision().answer());
        assertEquals(AnswerCache.PROTOCOL_VERSION, decision.decision().protocolVersion());
    }

    @Test
    void decisionIsNullWhenTaskKeyMissed() {
        AnswerCache cache = new AnswerCache();
        assertNull(cache.decide("不存在").decision());
    }

    @Test
    void decisionIsNullWhenExpired() {
        AnswerCache cache = new AnswerCache();
        String key = AnswerCache.taskKey(MESSAGES);
        Instant past = Instant.now().minusSeconds(600);
        cache.put(key, "旧答案", "m1", past);
        assertNull(cache.decide(key).decision());
    }

    @Test
    void taskKeyIsStableForSameQuestion() {
        assertEquals(AnswerCache.taskKey(MESSAGES), AnswerCache.taskKey(MESSAGES));
        assertTrue(AnswerCache.taskKey(MESSAGES).length() == 64);
    }
}

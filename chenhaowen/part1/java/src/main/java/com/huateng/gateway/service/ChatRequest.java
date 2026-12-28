package com.huateng.gateway.service;

import java.util.List;
import java.util.Map;

/** 统一请求；messages 沿用 OpenAI 消息格式（role/content）。 */
public record ChatRequest(
        String model,
        List<Map<String, String>> messages,
        boolean stream,
        Double temperature,
        Integer maxTokens,
        Map<String, Object> responseSchema) {
}

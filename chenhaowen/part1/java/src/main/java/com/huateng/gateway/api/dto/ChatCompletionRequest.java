package com.huateng.gateway.api.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.huateng.gateway.service.ChatRequest;
import java.util.List;
import java.util.Map;

/** 对外请求体，字段与 OpenAI Chat Completions 对齐；stream 默认 true。 */
public record ChatCompletionRequest(
        String model,
        List<Map<String, String>> messages,
        Boolean stream,
        Double temperature,
        @JsonProperty("max_tokens") Integer maxTokens,
        @JsonProperty("response_schema") Map<String, Object> responseSchema) {

    public boolean isStream() {
        return stream == null || stream;
    }

    public ChatRequest toChatRequest() {
        return new ChatRequest(model, messages, isStream(), temperature, maxTokens, responseSchema);
    }
}

package com.huateng.gateway.service;

/** 一次调用的 Token 用量；上游没给时保持 null，不伪造为 0。 */
public record Usage(long promptTokens, long completionTokens) {

    public long totalTokens() {
        return promptTokens + completionTokens;
    }

    public Usage plus(Usage other) {
        return new Usage(promptTokens + other.promptTokens, completionTokens + other.completionTokens);
    }
}

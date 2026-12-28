package com.huateng.gateway.service;

/** 统一流式增量：content / finish / usage。 */
public record StreamChunk(String kind, Object data) {

    public static StreamChunk content(String text) {
        return new StreamChunk("content", text);
    }

    public static StreamChunk finish(String reason) {
        return new StreamChunk("finish", reason);
    }

    public static StreamChunk usage(Usage usage) {
        return new StreamChunk("usage", usage);
    }
}

package com.huateng.gateway.service;

/** 一次 Agent 循环的最终结果。 */
public record AgentResult(
        String content,
        int steps,
        boolean fallback,
        /** 是否使用降级答案（同一问题近期成功生成的只读答案）。 */
        boolean degraded,
        Usage usage) {
}

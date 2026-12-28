package com.huateng.gateway.service;

import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class StructuredOutputTest {

    @Test
    void validFinishOutputPasses() {
        assertTrue(StructuredOutput.validate(
                "{\"action\":\"finish\",\"query\":null,\"answer\":\"配置在 gateway.yaml\"}").isEmpty());
    }

    @Test
    void validSearchDocsOutputPasses() {
        assertTrue(StructuredOutput.validate(
                "{\"action\":\"search_docs\",\"query\":\"网关配置\",\"answer\":null}").isEmpty());
    }

    @Test
    void invalidJsonIsRejected() {
        assertTrue(StructuredOutput.validate("不是 JSON").contains("输出不是合法 JSON"));
    }

    @Test
    void missingFieldsAreReported() {
        assertTrue(StructuredOutput.validate("{}").stream().anyMatch(e -> e.contains("缺少必填字段")));
    }

    @Test
    void extraFieldsAreRejected() {
        assertTrue(StructuredOutput.validate(
                "{\"action\":\"finish\",\"query\":null,\"answer\":\"好\",\"extra\":1}").stream()
                .anyMatch(e -> e.contains("额外字段")));
    }

    @Test
    void conflictingCombinationIsRejected() {
        assertTrue(StructuredOutput.validate(
                "{\"action\":\"search_docs\",\"query\":null,\"answer\":null}")
                .contains("action 为 search_docs 时 query 不能为空"));
        assertTrue(StructuredOutput.validate(
                "{\"action\":\"finish\",\"query\":\"x\",\"answer\":\"好\"}")
                .contains("action 为 finish 时 query 必须为 null"));
    }
}

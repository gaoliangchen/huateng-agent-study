package com.huateng.gateway.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * 模型结构化输出的统一定义与校验；与 Python 版 structured.py 对应。
 * 语义约定：action=search_docs 时 query 必须有值、answer 必须为 null；
 *          action=finish 时 answer 必须有值、query 必须为 null。
 */
public final class StructuredOutput {

    private StructuredOutput() {
    }

    /** 统一的模型输出结构（JSON Schema），随请求透传给支持原生约束的厂商。 */
    public static final Map<String, Object> AGENT_OUTPUT_SCHEMA = Map.of(
            "type", "object",
            "properties", Map.of(
                    "action", Map.of("type", "string", "enum", List.of("search_docs", "finish")),
                    "query", Map.of("type", List.of("string", "null")),
                    "answer", Map.of("type", List.of("string", "null"))),
            "required", List.of("action", "query", "answer"),
            "additionalProperties", false);

    private static final ObjectMapper MAPPER = new ObjectMapper();

    /**
     * 校验模型输出，返回逐条错误说明；空列表表示通过。
     * 覆盖三类问题：字段缺失、类型错误（含非法 JSON 与多余字段）、组合冲突。
     */
    public static List<String> validate(String text) {
        JsonNode data;
        try {
            data = MAPPER.readTree(text);
        } catch (Exception e) {
            return List.of("输出不是合法 JSON");
        }
        if (!data.isObject()) {
            return List.of("输出必须是 JSON 对象");
        }

        List<String> errors = new ArrayList<>();
        for (String field : List.of("action", "query", "answer")) {
            if (!data.has(field)) {
                errors.add(field + ": 缺少必填字段");
            }
        }
        // 多余字段检查
        data.fieldNames().forEachRemaining(name -> {
            if (!List.of("action", "query", "answer").contains(name)) {
                errors.add(name + ": 不允许的额外字段");
            }
        });
        JsonNode action = data.get("action");
        if (action != null && (!action.isTextual()
                || !List.of("search_docs", "finish").contains(action.asText()))) {
            errors.add("action: 必须是 search_docs 或 finish");
        }
        for (String field : List.of("query", "answer")) {
            JsonNode value = data.get(field);
            if (value != null && !value.isNull() && !value.isTextual()) {
                errors.add(field + ": 必须是字符串或 null");
            }
        }
        if (!errors.isEmpty()) {
            return errors;
        }

        String actionValue = action.asText();
        String query = data.get("query").isNull() ? null : data.get("query").asText();
        String answer = data.get("answer").isNull() ? null : data.get("answer").asText();
        if ("search_docs".equals(actionValue)) {
            if (query == null || query.isBlank()) {
                errors.add("action 为 search_docs 时 query 不能为空");
            } else if (answer != null) {
                errors.add("action 为 search_docs 时 answer 必须为 null");
            }
        } else {
            if (answer == null || answer.isBlank()) {
                errors.add("action 为 finish 时 answer 不能为空");
            } else if (query != null) {
                errors.add("action 为 finish 时 query 必须为 null");
            }
        }
        return errors;
    }
}

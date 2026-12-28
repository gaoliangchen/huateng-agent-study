package com.huateng.gateway.api;

import com.huateng.gateway.service.GatewayException;
import java.util.Map;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

/** 把 GatewayException 统一映射成 OpenAI 风格错误体。 */
@RestControllerAdvice
public class GlobalExceptionHandler {

    @ExceptionHandler(GatewayException.class)
    public ResponseEntity<Map<String, Object>> handleGatewayError(GatewayException error) {
        Map<String, Object> body = Map.of("error", Map.of(
                "message", error.getMessage(),
                "type", error.code(),
                "code", error.code(),
                // 权限不足时提示调用方走授权流程，而不是重试。
                "requires_authorization", error.authRequired()));
        ResponseEntity.BodyBuilder builder = ResponseEntity.status(error.statusCode());
        if (error.retryAfter() != null) {
            builder.header("Retry-After", error.retryAfter());
        }
        return builder.body(body);
    }
}

package com.huateng.gateway.service;

/** 统一异常：对应 Python 版 AdapterError，携带错误码与失败处理所需的信息。 */
public class GatewayException extends RuntimeException {

    private final int statusCode;
    private final String code;
    private final boolean retryable;
    private final String retryAfter;
    private final boolean authRequired;

    public GatewayException(int statusCode, String code, String message) {
        this(statusCode, code, message, false, null, false);
    }

    public GatewayException(int statusCode, String code, String message, boolean retryable) {
        this(statusCode, code, message, retryable, null, false);
    }

    public GatewayException(int statusCode, String code, String message,
                            boolean retryable, String retryAfter, boolean authRequired) {
        super(message);
        this.statusCode = statusCode;
        this.code = code;
        this.retryable = retryable;
        this.retryAfter = retryAfter;
        this.authRequired = authRequired;
    }

    public int statusCode() {
        return statusCode;
    }

    public String code() {
        return code;
    }

    public boolean retryable() {
        return retryable;
    }

    public String retryAfter() {
        return retryAfter;
    }

    /** 权限不足时置真：调用方应重新授权，而不是重试。 */
    public boolean authRequired() {
        return authRequired;
    }
}

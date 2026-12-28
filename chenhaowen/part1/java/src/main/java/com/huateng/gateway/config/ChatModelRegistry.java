package com.huateng.gateway.config;

import com.huateng.gateway.service.GatewayException;
import com.openai.client.OpenAIClientImpl;
import com.openai.core.ClientOptions;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.ollama.OllamaChatModel;
import org.springframework.ai.ollama.api.OllamaApi;
import org.springframework.ai.openai.OpenAiChatModel;
import org.springframework.ai.openai.http.okhttp.SpringAiOpenAiHttpClient;
import org.springframework.stereotype.Component;

/**
 * 按 provider 名称创建并复用 ChatModel。
 * 协议适配交给 Spring AI 官方实现，替代 Python 版手写的 adapters/ 包：
 * openai 类型覆盖 OpenAI 及兼容厂商（DeepSeek/通义/智谱/Kimi/方舟/Gemini 兼容端点），
 * ollama 类型对应本地模型。
 */
@Component
public class ChatModelRegistry {

    private final GatewayProperties properties;
    private final Map<String, ChatModel> models = new ConcurrentHashMap<>();

    public ChatModelRegistry(GatewayProperties properties) {
        this.properties = properties;
    }

    public ChatModel get(String provider) {
        return models.computeIfAbsent(provider, this::build);
    }

    private ChatModel build(String provider) {
        GatewayProperties.Provider config = properties.providers().get(provider);
        if (config == null) {
            throw new GatewayException(404, "provider_not_found", "未配置的厂商: " + provider);
        }
        if (config.isOllama()) {
            OllamaApi api = OllamaApi.builder().baseUrl(config.baseUrl()).build();
            return OllamaChatModel.builder()
                    .ollamaApi(api)
                    // 关闭 Spring AI 内部重试，由 AgentLoop 统一控制退避策略
                    .retryTemplate(new org.springframework.core.retry.RetryTemplate(
                            org.springframework.core.retry.RetryPolicy.withMaxRetries(0)))
                    .build();
        }
        if (config.apiKey() == null || config.apiKey().isBlank()) {
            // 空密钥直接本地拒绝：OpenAI SDK 在构建客户端时会校验凭据，
            // 这里提前映射成权限错误，避免变成 500，也省去一次注定失败的网络往返。
            throw new GatewayException(403, "permission_denied",
                    "厂商 " + provider + " 未配置 API Key，请设置对应环境变量后重试", false, null, true);
        }
        // Spring AI 2.0 改用 OpenAI 官方 Java SDK：ClientOptions + OpenAIClientImpl
        ClientOptions options = ClientOptions.builder()
                .baseUrl(config.baseUrl())
                .apiKey(config.apiKey() == null ? "" : config.apiKey())
                .httpClient(SpringAiOpenAiHttpClient.builder().build())
                // 关闭 SDK 内部重试，由 AgentLoop 统一控制
                .maxRetries(0)
                .build();
        return OpenAiChatModel.builder().openAiClient(new OpenAIClientImpl(options)).build();
    }
}

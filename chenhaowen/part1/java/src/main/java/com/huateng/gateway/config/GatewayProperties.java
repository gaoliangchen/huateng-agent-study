package com.huateng.gateway.config;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import org.springframework.boot.context.properties.ConfigurationProperties;

/** 网关配置；与 Python 版 Settings 对应，由 application.yml 的 gateway.* 注入。 */
@ConfigurationProperties(prefix = "gateway")
public record GatewayProperties(
        Map<String, Provider> providers,
        List<ModelConfig> models,
        Map<String, List<String>> fallbacks,
        Duration timeout,
        Integer maxSteps) {

    public GatewayProperties {
        providers = providers == null ? Map.of() : providers;
        models = models == null ? List.of() : models;
        fallbacks = fallbacks == null ? Map.of() : fallbacks;
        timeout = timeout == null ? Duration.ofSeconds(60) : timeout;
        maxSteps = maxSteps == null ? 6 : maxSteps;
    }

    /** 一个上游厂商；type 决定使用哪种 ChatModel 实现。 */
    public record Provider(String type, String baseUrl, String apiKey) {
        public boolean isOllama() {
            return "ollama".equalsIgnoreCase(type);
        }
    }

    /** 对外模型名到上游真实模型 ID 的映射。 */
    public record ModelConfig(String name, String provider, String model) {
    }
}

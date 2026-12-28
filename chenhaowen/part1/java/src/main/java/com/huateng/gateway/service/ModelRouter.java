package com.huateng.gateway.service;

import com.huateng.gateway.config.GatewayProperties;
import com.huateng.gateway.config.GatewayProperties.ModelConfig;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.springframework.stereotype.Component;

/** 模型路由：按对外模型名给出候选顺序（主模型 + 备用链）。 */
@Component
public class ModelRouter {

    private final GatewayProperties properties;

    public ModelRouter(GatewayProperties properties) {
        this.properties = properties;
    }

    public List<ModelConfig> candidates(String model) {
        ModelConfig primary = properties.models().stream()
                .filter(m -> m.name().equals(model))
                .findFirst()
                .orElseThrow(() -> new GatewayException(404, "model_not_found", "未登记的模型: " + model));
        List<ModelConfig> result = new ArrayList<>();
        result.add(primary);
        Set<String> seen = new HashSet<>();
        seen.add(primary.name());
        for (String name : properties.fallbacks().getOrDefault(model, List.of())) {
            properties.models().stream()
                    .filter(m -> m.name().equals(name) && seen.add(name))
                    .findFirst()
                    .ifPresent(result::add);
        }
        return result;
    }
}

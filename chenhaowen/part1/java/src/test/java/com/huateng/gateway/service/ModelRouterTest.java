package com.huateng.gateway.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.huateng.gateway.config.GatewayProperties;
import com.huateng.gateway.config.GatewayProperties.ModelConfig;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class ModelRouterTest {

    private GatewayProperties properties() {
        return new GatewayProperties(
                Map.of("p1", new GatewayProperties.Provider("openai", "http://a", ""),
                        "p2", new GatewayProperties.Provider("ollama", "http://b", "")),
                List.of(new ModelConfig("main", "p1", "m1"), new ModelConfig("spare", "p2", "m2")),
                Map.of("main", List.of("spare")),
                null, null);
    }

    @Test
    void candidatesContainPrimaryThenFallback() {
        ModelRouter router = new ModelRouter(properties());
        assertEquals(List.of("main", "spare"),
                router.candidates("main").stream().map(ModelConfig::name).toList());
    }

    @Test
    void modelWithoutFallbackHasSingleCandidate() {
        ModelRouter router = new ModelRouter(properties());
        assertEquals(1, router.candidates("spare").size());
    }

    @Test
    void unknownModelThrows404() {
        ModelRouter router = new ModelRouter(properties());
        GatewayException error = assertThrows(GatewayException.class, () -> router.candidates("missing"));
        assertEquals(404, error.statusCode());
        assertEquals("model_not_found", error.code());
    }
}

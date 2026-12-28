# 构建阶段：用 JDK 21 编译打包
FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /app
COPY pom.xml ./
# 先下载依赖，充分利用镜像层缓存
RUN mvn -q -B dependency:go-offline || true
COPY src ./src
RUN mvn -q -B -DskipTests package

# 运行阶段：只保留 JRE 与产物
FROM eclipse-temurin:21-jre
WORKDIR /app
COPY --from=build /app/target/llm-gateway-0.1.0.jar ./app.jar
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD ["java", "-version"]
ENTRYPOINT ["java", "-jar", "/app/app.jar"]

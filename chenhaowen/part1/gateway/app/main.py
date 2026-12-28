"""FastAPI 入口：uvicorn app.main:app --reload"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.adapters import AdapterError
from app.api.routes import router
from app.service.gateway import close_gateway, get_gateway


async def adapter_error_handler(request: Request, exc: AdapterError) -> JSONResponse:
    """把适配器异常统一映射成 OpenAI 风格的错误体。"""

    headers = {"Retry-After": exc.retry_after} if exc.retry_after else None
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": exc.message,
                "type": exc.code,
                "code": exc.code,
                # 权限不足时提示调用方走授权流程，而不是重试。
                "requires_authorization": exc.auth_required,
            }
        },
        headers=headers,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_gateway()  # 启动即加载配置，配置有误在启动阶段暴露
    yield
    await close_gateway()


def create_app() -> FastAPI:
    application = FastAPI(title="LLM 网关", version="0.1.0", lifespan=lifespan)
    application.add_exception_handler(AdapterError, adapter_error_handler)
    application.include_router(router)
    return application


app = create_app()

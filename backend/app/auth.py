from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

import bcrypt
import jwt
from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import InvalidTokenError
from pydantic import BaseModel, EmailStr, Field, field_validator
from pymongo.errors import DuplicateKeyError

from app.config import Settings
from app.db.mongo import get_db

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
bearer = HTTPBearer(auto_error=False)


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1)

    @field_validator("password")
    @classmethod
    def password_length(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes")
        return value


class UserResponse(BaseModel):
    id: str
    email: EmailStr
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


def user_response(user: dict) -> UserResponse:
    return UserResponse(id=str(user["_id"]), email=user["email"], created_at=user["created_at"])


def unauthorized() -> HTTPException:
    return HTTPException(status_code=401, detail="Invalid authentication credentials", headers={"WWW-Authenticate": "Bearer"})


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(data: Credentials, db: Annotated[Any, Depends(get_db)]) -> UserResponse:
    user_id = ObjectId()
    user = {
        "_id": user_id,
        "user_id": str(user_id),
        "email": data.email.strip().lower(),
        "password_hash": bcrypt.hashpw(data.password.encode(), bcrypt.gensalt()).decode(),
        "created_at": datetime.now(UTC),
    }
    try:
        await db.users.insert_one(user)
    except DuplicateKeyError as exc:
        raise HTTPException(status_code=409, detail="Email already registered") from exc
    return user_response(user)


@router.post("/login", response_model=TokenResponse)
async def login(data: Credentials, db: Annotated[Any, Depends(get_db)]) -> TokenResponse:
    user = await db.users.find_one({"email": data.email.strip().lower()})
    if not user or not bcrypt.checkpw(data.password.encode(), user["password_hash"].encode()):
        raise unauthorized()
    settings = Settings()
    token = jwt.encode(
        {"sub": str(user["_id"]), "exp": datetime.now(UTC) + timedelta(minutes=settings.jwt_expire_minutes)},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    return TokenResponse(access_token=token)


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    db: Annotated[Any, Depends(get_db)],
) -> UserResponse:
    if credentials is None:
        raise unauthorized()
    settings = Settings()
    try:
        payload = jwt.decode(credentials.credentials, settings.jwt_secret, algorithms=[settings.jwt_algorithm], options={"require": ["exp", "sub"]})
        user_id = ObjectId(payload["sub"])
    except (InvalidTokenError, InvalidId, TypeError) as exc:
        raise unauthorized() from exc
    user = await db.users.find_one({"_id": user_id, "user_id": str(user_id)})
    if user is None:
        raise unauthorized()
    return user_response(user)


@router.get("/me", response_model=UserResponse)
async def me(user: Annotated[UserResponse, Depends(get_current_user)]) -> UserResponse:
    return user

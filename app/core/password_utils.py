"""Utilitários de hash e verificação de senha com bcrypt direto (compatível com bcrypt>=4.1)."""

import bcrypt

_MAX_BCRYPT_BYTES = 72


def get_password_hash(password: str) -> str:
    """Gera hash bcrypt seguro para a senha informada."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > _MAX_BCRYPT_BYTES:
        raise ValueError("A senha excede o limite de 72 bytes suportado pelo bcrypt.")
    hashed = bcrypt.hashpw(password_bytes, bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifica se a senha em texto plano corresponde ao hash armazenado."""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > _MAX_BCRYPT_BYTES:
        return False
    try:
        return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))
    except ValueError:
        return False

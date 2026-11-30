import logging
from ipaddress import ip_address

from fastapi import Request

logger = logging.getLogger("uvicorn.error")


def client_host(request: Request) -> str:
    """Return the original client address, including when behind a trusted proxy."""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",", maxsplit=1)[0].strip()
    if request.client:
        return request.client.host
    return "unknown"


def connection_scope(host: str) -> str:
    """Classify direct LAN/loopback clients separately from internet clients."""
    try:
        address = ip_address(host)
    except ValueError:
        return "unknown"
    if address.is_private or address.is_loopback or address.is_link_local:
        return "local"
    return "remote"


def log_connection(request: Request, message: str, *args: object) -> None:
    host = client_host(request)
    logger.info(
        "%s | connection=%s client=%s",
        message % args if args else message,
        connection_scope(host),
        host,
    )

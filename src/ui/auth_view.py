# Python 3.11 | Gradio >= 4.20 | src/ui/auth_view.py
from __future__ import annotations
import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import gradio as gr


USERS_FILE = Path("data/processed/users_auth.json")


def _hash_password(password: str, salt: bytes) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, digest_hex = stored_hash.split("$", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _load_users() -> Dict[str, Dict[str, str]]:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if USERS_FILE.exists():
        try:
            with USERS_FILE.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, dict) and data:
                    return data
        except Exception:
            pass

    default_email = "investigador@agromuronto.com"
    default_pass = os.getenv("AGRO_DEMO_PASS", "123456")
    users = {
        default_email: {
            "nombre": "Investigador AgroMüröntö",
            "password_hash": _hash_password(default_pass, b"muronto_default_salt"),
        }
    }
    _save_users(users)
    return users


def _save_users(users: Dict[str, Dict[str, str]]) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with USERS_FILE.open("w", encoding="utf-8") as fh:
        json.dump(users, fh, ensure_ascii=False, indent=2)


def _find_logo_path() -> Path | None:
    candidates = [
        Path("assets/logo_muronto.png"),
        Path("assets/logo_muronto.jpg"),
        Path("assets/logo_muronto.jpeg"),
        Path("assets/logo_muronto.webp"),
        Path("assets/logo.png"),
        Path("assets/logo.jpg"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _render_logo_html() -> str:
    logo_path = _find_logo_path()
    if logo_path is not None:
        ext = logo_path.suffix.lower().lstrip(".")
        if ext == "jpg":
            ext = "jpeg"
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        img_tag = (
            f'<img src="data:image/{ext};base64,{b64}" alt="Logo AgroMüröntö IA" '
            f'style="width:110px;height:110px;border-radius:50%;object-fit:cover;'
            f'border:3px solid #22d3ee;box-shadow:0 6px 20px rgba(0,0,0,0.35);" />'
        )
    else:
        img_tag = (
            '<div style="width:110px;height:110px;border-radius:50%;margin:0 auto;'
            'background:linear-gradient(135deg,#0ea5e9,#10b981);display:flex;'
            'align-items:center;justify-content:center;font-size:42px;color:#fff;'
            'border:3px solid #22d3ee;">🌱</div>'
        )

    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;text-align:center;margin-bottom:8px;">
        {img_tag}
        <h2 style="margin:12px 0 2px 0;font-size:1.65rem;font-weight:700;">AgroMüröntö</h2>
        <div style="font-size:0.78rem;letter-spacing:0.12em;text-transform:uppercase;opacity:0.8;">
            CENTRO DE INNOVACIÓN PARA EL DESARROLLO
        </div>
    </div>
    """


def build_login_panel(
    session_state: gr.State,
    login_container: gr.Column,
    app_container: gr.Column,
    session_badge: gr.Markdown,
    logout_btn: gr.Button,
) -> None:
    """Iniciar Sesión y Crear Cuenta."""
    with login_container:
        with gr.Row():
            with gr.Column(scale=1, min_width=100):
                pass
            with gr.Column(scale=2, min_width=360):
                gr.HTML(_render_logo_html())

                with gr.Tabs():
                    with gr.TabItem("Iniciar Sesión"):
                        login_email = gr.Textbox(
                            label="Correo Electrónico",
                            value="investigador@agromuronto.com",
                            placeholder="correo@ejemplo.com",
                        )
                        login_password = gr.Textbox(
                            label="Contraseña",
                            value="",
                            type="password",
                            placeholder="Ingresa tu contraseña",
                        )
                        login_btn = gr.Button("Ingresar al Sistema", variant="primary")
                        login_status = gr.Markdown("")
                        gr.Markdown(
                            "<div style='text-align:center;font-size:0.82rem;opacity:0.75;margin-top:6px;'>"
                            "Acceso demo rápido: <b>investigador@agromuronto.com</b> / <b>123456</b>"
                            "</div>"
                        )

                    with gr.TabItem("Crear Cuenta"):
                        reg_name = gr.Textbox(
                            label="Nombre Completo",
                            placeholder="Ej. Franklin Muñoz",
                        )
                        reg_email = gr.Textbox(
                            label="Correo Electrónico",
                            placeholder="correo@ejemplo.com",
                        )
                        reg_password = gr.Textbox(
                            label="Contraseña",
                            type="password",
                            placeholder="Mínimo 6 caracteres",
                        )
                        reg_password_confirm = gr.Textbox(
                            label="Confirmar Contraseña",
                            type="password",
                            placeholder="Repite tu contraseña",
                        )
                        register_btn = gr.Button("Registrarme y Entrar", variant="primary")
                        reg_status = gr.Markdown("")

            with gr.Column(scale=1, min_width=100):
                pass

    def _do_login(email: str, password: str):
        clean_email = (email or "").strip().lower()
        pwd = password or ""
        if not clean_email or not pwd:
            return (
                session_state.value,
                gr.update(visible=True),
                gr.update(visible=False),
                "⚠️ Completa tu correo electrónico y contraseña.",
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )

        users = _load_users()
        record = users.get(clean_email)
        if not record or not _verify_password(pwd, record["password_hash"]):
            return (
                session_state.value,
                gr.update(visible=True),
                gr.update(visible=False),
                "❌ Correo o contraseña incorrectos.",
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )

        session_payload = {"email": clean_email, "nombre": record["nombre"]}
        badge = f"👤 *Sesión activa:* {record['nombre']} ({clean_email})"
        return (
            session_payload,
            gr.update(visible=False),
            gr.update(visible=True),
            "",
            gr.update(value=badge, visible=True),
            gr.update(visible=True),
        )

    def _do_register(nombre: str, email: str, pwd: str, pwd_confirm: str):
        clean_name = (nombre or "").strip()
        clean_email = (email or "").strip().lower()
        p1 = pwd or ""
        p2 = pwd_confirm or ""

        if not clean_name or not clean_email or not p1:
            return (
                session_state.value,
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                "⚠️ Completa nombre, correo y contraseña.",
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )
        if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
            return (
                session_state.value,
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                "⚠️ Ingresa un correo electrónico válido.",
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )
        if len(p1) < 6:
            return (
                session_state.value,
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                "⚠️ La contraseña debe tener al menos 6 caracteres.",
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )
        if p1 != p2:
            return (
                session_state.value,
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                "⚠️ Las contraseñas no coinciden.",
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )

        users = _load_users()
        if clean_email in users:
            return (
                session_state.value,
                gr.update(visible=True),
                gr.update(visible=False),
                "",
                "⚠️ Ese correo ya está registrado. Ve a *Iniciar Sesión*.",
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )

        salt = os.urandom(16)
        users[clean_email] = {
            "nombre": clean_name,
            "password_hash": _hash_password(p1, salt),
        }
        _save_users(users)

        session_payload = {"email": clean_email, "nombre": clean_name}
        badge = f"👤 *Sesión activa:* {clean_name} ({clean_email})"
        return (
            session_payload,
            gr.update(visible=False),
            gr.update(visible=True),
            "",
            "✅ Cuenta creada correctamente.",
            gr.update(value=badge, visible=True),
            gr.update(visible=True),
        )

    login_outputs = [
        session_state, login_container, app_container, login_status, session_badge, logout_btn
    ]
    login_btn.click(fn=_do_login, inputs=[login_email, login_password], outputs=login_outputs)
    login_password.submit(fn=_do_login, inputs=[login_email, login_password], outputs=login_outputs)

    reg_outputs = [
        session_state, login_container, app_container, login_status, reg_status,
        session_badge, logout_btn,
    ]
    register_btn.click(
        fn=_do_register,
        inputs=[reg_name, reg_email, reg_password, reg_password_confirm],
        outputs=reg_outputs,
    )
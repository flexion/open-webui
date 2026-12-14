"""Flexion: an org-wide default system prompt for models that have none of their own.

Admins can set `system` in DEFAULT_MODEL_PARAMS (env var, or Admin > Settings >
Models > defaults). main.py merges those defaults into each chat request's
params, but nothing applies `system` from there: payload.apply_params_to_form_data
drops it as an Open WebUI-only param, and routers/openai.py applies only the
system prompt stored on a workspace model. So the default never reached a model.

This applies it in the chat pipeline. A workspace model with its own system
prompt keeps it alone (routers/openai.py applies that one). The user's own system
prompt (Settings or Chat Controls) is kept, after the default.
"""

from open_webui.models.config import Config
from open_webui.models.models import Models
from open_webui.utils.payload import apply_system_prompt_to_body


async def get_default_system_prompt() -> str:
    default_params = await Config.get('models.default_params', {}) or {}
    system = default_params.get('system') if isinstance(default_params, dict) else None
    return system.strip() if isinstance(system, str) else ''


async def model_has_own_system_prompt(model_id: str | None) -> bool:
    if not model_id:
        return False
    model_info = await Models.get_model_by_id(model_id)
    params = model_info.params.model_dump() if model_info and model_info.params else {}
    return bool(params.get('system'))


async def apply_default_system_prompt(form_data: dict, model: dict, metadata: dict, user) -> dict:
    system = await get_default_system_prompt()
    if not system or await model_has_own_system_prompt(model.get('id')):
        return form_data
    return await apply_system_prompt_to_body(system, form_data, metadata, user)

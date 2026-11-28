from typing_extensions import override
from comfy_api.latest import ComfyExtension, io

from .nodes import SamplerSelfRefinePlus


WEB_DIRECTORY = "./web"


class SelfRefiningSamplerPlusExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [SamplerSelfRefinePlus]


async def comfy_entrypoint() -> SelfRefiningSamplerPlusExtension:
    return SelfRefiningSamplerPlusExtension()

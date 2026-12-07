from inspect_ai.model import modelapi


@modelapi(name="spt")
def spt_inspect_model():
    from .inspect_spt import InspectSPT

    return InspectSPT

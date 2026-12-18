"""gpt-oss for iron_export_lm.py (MODEL iron_gptoss_lm:GptOss): its arguments and its installs.

iron_gptoss reads the places of a layer's experts (GPTOSS_EXPERT_PLACES, in iron_gptoss_moe) and
whether the decode step routes on the host (GPTOSS_HOST_ROUTE) as it is imported, into its
classes' bodies: this module, which iron_export_lm.py imports before the arguments are read, sets
them from the arguments first and imports it then (iron_export_lm.py's module protocol).
"""

import os
import sys


def bonsaiai_arguments(ap, name: str) -> None:
    ap.add_argument("--attn", choices=("q8", "q4", "bf16"), default="q8",
                    help="the attention's projections: q8 (8.5 bits a weight), q4 or bf16 (the experts are mx4, "
                         "the checkpoint's MXFP4)")
    ap.add_argument("--head", choices=("q4", "q6", "q8", "bf16"), default="q4", help="the head's format")
    ap.add_argument("--expert-places", type=int, default=None, metavar="N",
                    help="N places of an expert's tables a layer (a multiple of 4, at most 56), the experts in "
                         "experts.bin and copied into a place when chosen (bonsaiai's pool.go): GPTOSS_EXPERT_PLACES")
    ap.add_argument("--host-route", action="store_true",
                    help="the decode step's routing on the host (always for 128 experts): GPTOSS_HOST_ROUTE")
    ap.add_argument("--host-attn", action="store_true",
                    help="the decode step's full layers' attention on the host, in float32: GPTOSS_HOST_ATTN")


def bonsaiai_model(a, name: str):
    if name != "GptOss":
        raise SystemExit(f"{__name__} makes GptOss, not {name}")
    if a.expert_places is not None:  # read when iron_gptoss_moe is first imported
        if "iron_gptoss_moe" in sys.modules:
            raise SystemExit("--expert-places: iron_gptoss_moe is imported already")
        os.environ["GPTOSS_EXPERT_PLACES"] = str(a.expert_places)
    if a.host_route:
        os.environ["GPTOSS_HOST_ROUTE"] = "1"
    if a.host_attn:
        os.environ["GPTOSS_HOST_ATTN"] = "1"
    import iron_gptoss

    # the experts are mx4 (the checkpoint's MXFP4)
    iron_gptoss.install(attn=a.attn, head=a.head, out=a.out)
    return iron_gptoss.GptOss

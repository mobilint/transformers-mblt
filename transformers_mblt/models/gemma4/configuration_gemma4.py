"""Configuration for the Mobilint Gemma 4 language model.

The language MXQ (qbcompiler ``--part language``, artifact ``<model>_language.mxq``) holds the text decoder and the
LM head. The two embedding lookups stay on the host: the token embeddings and the per-layer embeddings (PLE).

Upstream ``transformers.models.gemma4`` is required; on Transformers releases without it this module fails to import
and :func:`transformers_mblt.register` skips the architecture.
"""

from functools import wraps

from transformers.models.auto.configuration_auto import AutoConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from ...utils.configuration_utils import MobilintConfigMixin


class MobilintGemma4TextConfig(MobilintConfigMixin, Gemma4TextConfig):
    """Gemma 4 language model backed by one language MXQ.

    ``final_logit_softcapping`` is applied on the host, because the MXQ returns the LM head's raw logits. Set it to
    ``null`` only for an MXQ that already applies it.
    """

    model_type = "mobilint-gemma4_text"

    @wraps(Gemma4TextConfig.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The embedding tables run on the host and the LM head inside the MXQ, so the two are never tied here.
        self.tie_word_embeddings = False


AutoConfig.register("mobilint-gemma4_text", MobilintGemma4TextConfig)

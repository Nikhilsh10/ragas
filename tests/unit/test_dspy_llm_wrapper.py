import pytest
from unittest.mock import MagicMock

try:
    import dspy
    DSPY_AVAILABLE = True
except ImportError:
    DSPY_AVAILABLE = False


@pytest.mark.skipif(not DSPY_AVAILABLE, reason="dspy-ai not installed")
def test_inspect_history_zero():
    from ragas.optimizers.dspy_llm_wrapper import RagasDSPyLM

    mock_llm = MagicMock()
    wrapper = RagasDSPyLM(ragas_llm=mock_llm)
    
    # Add some dummy history
    wrapper.history = [{"prompt": "test", "response": "test"}]
    
    assert wrapper.inspect_history(0) == []

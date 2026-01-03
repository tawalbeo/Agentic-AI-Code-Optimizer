"""FFT agent for detecting FFT-like code and recommending optimized transforms."""
from typing import Dict, Any
from agents.base_agent import BaseAgent


class FFTAgent(BaseAgent):
    def __init__(self):
        super().__init__("FFTAgent")

    def can_optimize(self, code: str, features: Dict[str, Any]) -> bool:
        # Heuristic: if function works on 1D arrays or indicates transforms
        matrix_shape = features.get('matrix_shape')
        # FFT often works on 1D arrays or power-of-two lengths
        if matrix_shape is None and features.get('loop_depth', 0) <= 1:
            return True
        return False

    def optimize(self, code: str, features: Dict[str, Any]) -> Dict[str, Any]:
        self.optimization_count += 1

        optimized_c = "// FFT suggested: call FFTW or vendor FFT; consider in-place radix-2" + "\n" + code
        py_code = (
            "import numpy as np\n\n"
            "def fft_optimized(x):\n"
            "    # Use NumPy/FFTW-backed FFT where possible\n"
            "    return np.fft.fft(x)\n"
        )

        return {
            'optimized_code': optimized_c,
            'technique': 'fft',
            'parameters': {},
            'py_impl': py_code,
            'confidence': 0.8
        }

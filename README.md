# DNSPrism PoC (Interim Project Demonstration)
Pipeline: load -> session-level split + leakage audit -> scaler -> RF / 1D-CNN / MLP -> KernelSHAP + GradientSHAP
-> deletion-fidelity + stability -> timing harness (CPU, 1 thread, batch 1, warm-up discarded), light vs heavy.

    pip install numpy pandas scikit-learn scipy torch shap pytest
    pytest -q
    python run_poc.py --synthetic            # smoke test: numbers are NOT results
    python run_poc.py --csv <file> --label-col <L> --session-col <S> --category-col <C>

Status: runs end-to-end on synthetic data. Not yet run on CIC-Bell-DNS-EXF-2021: the loader's column
mapping and the choice of tabular features vs query characters must be checked against the real files.
Planned, not built: t4 alerting, FastSHAP, LIME, CNN-LSTM, statistical tests (Wilcoxon/Holm), perturbation sweep.

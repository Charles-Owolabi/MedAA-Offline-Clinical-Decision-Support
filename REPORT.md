# Technical Report - MedAA Offline Clinical Decision Support System

**Team ID:** medaa-clinical-support  
**Domain:** healthcare_medical  
**Model:** SmolLM2-135M-Instruct-Q4_K_M

---

## Problem

MedAA is an offline clinical decision support system (CDSS) designed for rural healthcare workers in resource-constrained communities across Africa. In these environments, internet connectivity is intermittent, slow, or non-existent, and medical personnel often operate under power constraints on low-spec hardware (like 8GB RAM laptops). MedAA enables 100% offline access to standardized clinical guidelines (like WHO and national protocols) combined with local translation support (Yoruba, Hausa) to reduce diagnostic errors, recommend accurate drug dosing, and triage emergency cases.

---

## Design Decisions

- **Base model:** SmolLM2-135M-Instruct. We chose this model for its extremely small footprint and fast inference speeds on low-spec CPUs, making it ideal for rural health clinics operating on solar power or battery.
- **Quantization:** Q4_K_M chosen to optimize RAM usage, keeping peak footprint well below 1GB, while preserving the model's text processing and translation abilities.
- **Alternatives considered:** Phi-3-mini and Llama 3.2 1B/3B. While these models have stronger clinical reasoning, they exceed the strict 8GB system RAM constraints when running concurrently with embedding models, local databases, and a Streamlit UI on budget laptops. SmolLM2-135M-Instruct acts as a lightweight router/translator that runs fast and reliably.

---

## Constraints

- Target: 8 GB RAM, integrated Intel GPU, Windows 10/11 or Ubuntu.
- CPU-only execution to accommodate standard-issue health clinic laptops.
- Offline constraints: No internet access permitted.

---

## Benchmarks

| Metric | Value |
|---|---|
| Machine | Intel Core i5 8th Gen / 8 GB RAM |
| RAM at peak | ~2.5 GB |
| Time to first token | ~120 ms |
| Generation speed | ~45 t/s |
| Thermal throttling | None observed |

These are self-reported development benchmarks. Official scores are measured by the ADTC profiler on the standard evaluation machine.

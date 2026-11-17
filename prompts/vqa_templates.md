# VQA Input & Prompt Templates

## 1. Compact Models (`Florence-2-base-ft`: `A0`, `B_CE`, `C_CORAL`, `D_SACORN`, `E_CLBRIDGE`)
- **Input Image Resolution:** Fixed `768 x 768` RGB processed via `AutoProcessor.from_pretrained("microsoft/Florence-2-base-ft")`.
- **Prompt Wrapper:**
  ```text
  <VQA> {question}
  ```
- **Decoding (Official Test / Internal Val / Track B):** `num_beams = 3` (and `num_beams = 1` greedy sweep in Track B4), `max_new_tokens = 48`, `do_sample = False`.

## 2. External Generalist Comparator (`SimulaMet/Qwen2.5-VL-KvasirVQA-x1-ft`, 8.3B)
- **Precision:** `torch.bfloat16`.
- **Prompt Wrapper:** Official `Qwen2.5-VL` chat template (`apply_chat_template`) with native dynamic vision resolution and image+question user turn.
- **Decoding (Official Evaluation & Track B4):** `do_sample = False`, `max_new_tokens = 48` (plus `max_new_tokens = 128` verification in Track B4).

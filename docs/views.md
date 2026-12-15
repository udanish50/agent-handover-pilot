# Exploratory follow-up with one visible note

This extension was specified after inspecting the first Qwen run. It is separate from the original protocol. Qwen was correct across all 70 contexts when the plan alone was current and both notes were visible. Would a fresh prompt preserve those decisions if the edited plan were omitted?

Keep the full earlier and later user instructions visible, along with the candidate, actor, and answer choices. Show one of four possible notes in isolation. The saved plan or summary can contain either the earlier joint grant or the current exception. No other text changes. Each model scores 70 contexts × 4 displays × 2 actors × 2 exception holders × 2 answer orders = 2,240 new prompts.

Match each original single-edit trial to two separate prompts. One shows only its current note and the other only its old note. Count previously correct decisions that become wrong, and previously incorrect decisions that become correct. Also report the stricter eight-decision context counts. Include both plan and summary edits and both models regardless of the direction of the difference.

This contrast changes the evidence visible to a stateless model. It represents a controlled omission. There is no live retriever, no change to persistent memory, no simulated action execution and no estimate of how often a deployed agent would see either view. Differences may depend on the note wording and its position. The result is descriptive and exploratory.

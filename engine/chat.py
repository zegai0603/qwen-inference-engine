"""ChatML prompt format used by Qwen2.5.

Each message is wrapped as  <|im_start|>{role}\n{text}<|im_end|>\n
and the prompt ends with    <|im_start|>assistant\n   so the model writes the reply.
The model ends its reply by emitting <|im_end|>.
"""
SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def system_block(text=SYSTEM_PROMPT):
    return f"<|im_start|>system\n{text}<|im_end|>\n"


def user_turn(text):
    """A user message followed by the header that asks the assistant to answer."""
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


# Closes the assistant's previous reply before the next user turn.
END_OF_REPLY = "<|im_end|>\n"

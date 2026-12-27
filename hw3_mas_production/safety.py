import hashlib
 
class LoopDetector:
    """Детекція зациклення agent — повторюваних tool calls."""
 
    def __init__(self, max_repeats: int = 3):
        self.recent_calls: list[str] = []
        self.max_repeats = max_repeats
 
    def check(self, tool_name: str, args: dict) -> bool:
        """Перевірити, чи виклик повторюється.
 
        Returns:
            True якщо зациклення виявлено.
        """
        call_hash = hashlib.md5(
            f'{tool_name}:{sorted(args.items())}'.encode()
        ).hexdigest()
        self.recent_calls.append(call_hash)
        # Перевірити останні N викликів
        if len(self.recent_calls) >= self.max_repeats:
            last_n = self.recent_calls[-self.max_repeats:]
            if len(set(last_n)) == 1:  # всі однакові
                return True  # Зациклення!
        return False

"""
legacy/ - справочный архив запрещённых подходов.

ЗАПРЕЩЁННЫЙ ПОДХОД (заученные ответы), не подключать.

Содержимое:
  - legacy_regex.py   regex/шаблонные ответы из inference/osa_bot.py
                       (HARDCODED_ANSWERS, SMALLTALK_ANSWERS,
                       _try_hardcoded, _try_smalltalk)
  - knowledge_base.py  копия inference/knowledge_base.py (120 шаблонных
                       записей exact/substring/fuzzy)

Рабочий код НЕ импортирует ничего отсюда.
"""

import os

# Отметка для проверок: если в рабочем коде есть "from legacy" или
# "import legacy" - значит запрещённый подход снова подключили.
BANNED_IMPORT_MARKERS = ("from legacy", "import legacy")

__all__ = ["BANNED_IMPORT_MARKERS"]

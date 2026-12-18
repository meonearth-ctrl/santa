# clipboard_manager.py
# Delivers transcribed text to the active app: either pastes (clipboard + Ctrl/Cmd+V,
# restoring the user's prior clipboard) or types it directly via SendInput, with an
# optional auto-Enter for chat apps. Cross-platform through the platform.keyboard layer.
# The prior clipboard is restored on a background timer, so the app is ready for
# the next dictation the moment the paste keystroke has been sent.

import logging
import threading
import time
from typing import Optional

import pyperclip

from .platform import keyboard
from .utils import parse_hotkey

class ClipboardManager:
    def __init__(self, auto_paste, delivery_method, paste_hotkey,
                 paste_pre_paste_delay, paste_preserve_clipboard,
                 paste_clipboard_restore_delay,
                 type_also_copy_to_clipboard, type_auto_enter_delay,
                 type_auto_enter_delay_per_100_chars,
                 macos_key_simulation_delay):
        self.logger = logging.getLogger(__name__)
        self.auto_paste = auto_paste
        self.delivery_method = keyboard.validate_delivery_method(delivery_method)
        self.paste_hotkey = paste_hotkey
        self.paste_keys = parse_hotkey(paste_hotkey)
        self.paste_pre_paste_delay = paste_pre_paste_delay
        self.paste_preserve_clipboard = paste_preserve_clipboard
        self.paste_clipboard_restore_delay = paste_clipboard_restore_delay
        self.type_also_copy_to_clipboard = type_also_copy_to_clipboard
        self.type_auto_enter_delay = type_auto_enter_delay
        self.type_auto_enter_delay_per_100_chars = type_auto_enter_delay_per_100_chars
        keyboard.set_delay(macos_key_simulation_delay)
        # (original clipboard, text we pasted, timer) while a restore is pending
        self._pending_restore = None
        self._restore_lock = threading.Lock()
        if self.delivery_method == "paste":
            self._test_clipboard_access()
        self._print_status()

    def _test_clipboard_access(self):
        try:
            pyperclip.paste()
            self.logger.info("Clipboard access test successful")

        except Exception as e:
            self.logger.error(f"Clipboard access test failed: {e}")
            raise

    def _print_status(self):
        hotkey_display = self.paste_hotkey.upper()
        if self.auto_paste:
            if self.delivery_method == "type":
                print("   ✓ Auto-paste is ENABLED using direct text injection")
            else:
                print(f"   ✓ Auto-paste is ENABLED using clipboard paste ({hotkey_display})")
        else:
            print(f"   ✗ Auto-paste is DISABLED - paste manually with {hotkey_display}")

    # May the app put text on the clipboard WITHOUT the user asking?
    #
    # `type_also_copy_to_clipboard: false` with delivery_method "type" is an
    # explicit request for clipboard-free dictation, usually because a
    # clipboard manager is logging history or the machine is shared. The
    # delivery path already respected it; the recovery paths did not
    # (issue #12). An explicit Copy button is always still allowed - this
    # governs automatic copies only.
    @property
    def silent_copy_allowed(self) -> bool:
        if self.delivery_method == "type":
            return bool(self.type_also_copy_to_clipboard)
        return True

    def copy_text(self, text: str) -> bool:
        if not text:
            return False

        try:
            self.logger.info(f"Copying text to clipboard ({len(text)} chars)")
            pyperclip.copy(text)
            return True

        except Exception as e:
            self.logger.error(f"Failed to copy text to clipboard: {e}")
            return False

    def get_clipboard_content(self) -> Optional[str]:
        try:
            clipboard_content = pyperclip.paste()

            if clipboard_content:
                return clipboard_content
            else:
                return None

        except Exception as e:
            self.logger.error(f"Failed to paste text from clipboard: {e}")
            return None

    def copy_with_notification(self, text: str) -> bool:
        if not text:
            return False

        success = self.copy_text(text)

        if success:
            print("   ✓ Copied to clipboard")
            print("   ✓ You can now paste with Ctrl+V in any application!")

        return success

    def clear_clipboard(self) -> bool:
        try:
            pyperclip.copy("")
            return True

        except Exception as e:
            self.logger.error(f"Failed to clear clipboard: {e}")
            return False

    def _type_delivery(self, text: str) -> bool:
        try:
            keyboard.type_text(text)
            if self.type_also_copy_to_clipboard:
                pyperclip.copy(text)
            print("   ✓ Auto-pasted via text injection")
            return True
        except Exception as e:
            self.logger.error(f"Failed to inject text: {e}")
            return False

    def _clipboard_paste(self, text: str) -> bool:
        try:
            original_content = None
            if self.paste_preserve_clipboard:
                original_content = self._take_pending_original()
                if original_content is None:
                    original_content = pyperclip.paste()

            if not self.copy_text(text):
                return False

            time.sleep(self.paste_pre_paste_delay)
            keyboard.send_hotkey(*self.paste_keys)

            print("   ✓ Auto-pasted via key simulation")

            if original_content is not None:
                self._schedule_restore(original_content, text)

            return True

        except Exception as e:
            self.logger.error(f"Failed to simulate paste keypress: {e}")
            return False

    # ── Background clipboard restore ─────────────────────────────────────
    def _schedule_restore(self, original_content: str, pasted_text: str) -> None:
        """Put the user's clipboard back after the target app has had time to
        read the paste, without blocking the next dictation."""
        timer = threading.Timer(self.paste_clipboard_restore_delay, self._restore_clipboard)
        timer.daemon = True
        with self._restore_lock:
            self._pending_restore = (original_content, pasted_text, timer)
        timer.start()

    def _restore_clipboard(self) -> None:
        with self._restore_lock:
            pending, self._pending_restore = self._pending_restore, None
        if pending is None:
            return
        original_content, pasted_text, _ = pending
        try:
            # The user copied something new meanwhile: theirs wins.
            if pyperclip.paste() == pasted_text:
                pyperclip.copy(original_content)
        except Exception as e:
            self.logger.warning(f"Could not restore clipboard: {e}")

    def _take_pending_original(self) -> Optional[str]:
        """A second paste before the first restore ran: cancel that restore and
        carry its original clipboard forward, so it is never lost."""
        with self._restore_lock:
            pending, self._pending_restore = self._pending_restore, None
        if pending is None:
            return None
        original_content, _, timer = pending
        timer.cancel()
        return original_content

    def execute_delivery(self, text: str) -> bool:
        if self.delivery_method == "type":
            return self._type_delivery(text)
        else:
            return self._clipboard_paste(text)

    def send_enter_key(self) -> bool:
        try:
            self.logger.info("Sending ENTER key to active application")
            keyboard.send_key('enter')
            print("   ✓ Text submitted with ENTER!")

            return True

        except Exception as e:
            self.logger.error(f"Failed to send ENTER key: {e}")
            return False

    def deliver_transcription(self,
                              transcribed_text: str,
                              use_auto_enter: bool = False) -> bool:

        try:
            if self.auto_paste:
                success = self.execute_delivery(transcribed_text)
                if success and use_auto_enter:
                    if self.delivery_method == "type":
                        delay = self.type_auto_enter_delay + len(transcribed_text) / 100 * self.type_auto_enter_delay_per_100_chars
                        if delay > 0:
                            time.sleep(delay)
                    success = self.send_enter_key()
            else:
                print("📋 Copying to clipboard...")
                success = self.copy_with_notification(transcribed_text)

            return success

        except Exception as e:
            self.logger.error(f"Delivery workflow failed: {e}")
            return False

    def update_auto_paste(self, enabled: bool):
        self.auto_paste = enabled
        self._print_status()

# Copyright 2015 Google Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Verify that the generated code is valid code.

This takes a line of code and "normalizes" it. I.e., it transforms the snippet
into something that has the potential to compile.

    VerifyCode(): the main function exported by this module.
"""

import ast
import re
import sys
import textwrap


class InternalError(Exception):
  """Internal error in verifying formatted code."""
  pass


def VerifyCode(code):
  """Verify that the reformatted code is syntactically correct.

  Arguments:
    code: (unicode) The reformatted code snippet.

  Raises:
    SyntaxError if the code was reformatted incorrectly.
  """
  try:
    compile(textwrap.dedent(code).encode('UTF-8'), '<string>', 'exec')
  except SyntaxError:
    try:
      ast.parse(textwrap.dedent(code.lstrip('\n')).lstrip(), '<string>', 'exec')
    except SyntaxError:
      try:
        normalized_code = _NormalizeCode(code)
        compile(normalized_code.encode('UTF-8'), '<string>', 'exec')
      except SyntaxError:
        raise InternalError(sys.exc_info()[1])


def _NormalizeCode(code):
    """Make sure that the code snippet is compilable."""
    lines = code.splitlines()
    normalized_lines = []
    
    for i, line in enumerate(lines):
        stripped_line = line.lstrip()
        
        # Handle standalone else/elif/except/finally blocks
        if stripped_line.startswith(('else:', 'elif ', 'except', 'finally:')):
            # Add a minimal if/try block before else/elif/except/finally
            indent = len(line) - len(stripped_line)
            if stripped_line.startswith('else:') or stripped_line.startswith('elif '):
                normalized_lines.append(' ' * indent + 'if True:')
                normalized_lines.append(' ' * (indent + 4) + 'pass')
            elif stripped_line.startswith(('except', 'finally:')):
                normalized_lines.append(' ' * indent + 'try:')
                normalized_lines.append(' ' * (indent + 4) + 'pass')
        
        normalized_lines.append(line)
    
    normalized_code = '\n'.join(normalized_lines)
    
    # Dedent the normalized code
    normalized_code = textwrap.dedent(normalized_code)
    
    return normalized_code

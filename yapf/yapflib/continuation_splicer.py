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
"""Insert "continuation" nodes into lib2to3 tree.

The "backslash-newline" continuation marker is shoved into the node's prefix.
Pull them out and make it into nodes of their own.

  SpliceContinuations(): the main funciton exported by this module.
"""

from lib2to3 import pytree

from yapf.yapflib import format_token


def SpliceContinuations(tree):
    """Given a pytree, splice the continuation marker into nodes.

  Arguments:
    tree: (pytree.Node) The tree to work on. The tree is modified by this
      function.
  """
    if isinstance(tree, pytree.Node):
        # Process children first (post-order traversal)
        for child in tree.children[:]:  # Use slice to avoid modification during iteration
            SpliceContinuations(child)
    
    elif isinstance(tree, pytree.Leaf):
        # Look for continuation markers in the leaf's prefix
        prefix = tree.prefix
        if '\\\n' in prefix:
            # Find the position of the continuation marker
            parts = prefix.split('\\\n', 1)
            if len(parts) == 2:
                before_continuation = parts[0]
                after_continuation = parts[1]
                
                # Create a continuation token
                continuation_token = format_token.FormatToken(
                    name='BACKSLASH',
                    value='\\',
                    type=None,
                    prefix=before_continuation,
                    newlines=1
                )
                
                # Update the current leaf's prefix
                tree.prefix = after_continuation
                
                # If this leaf has a parent, insert the continuation token before it
                if tree.parent:
                    parent = tree.parent
                    index = parent.children.index(tree)
                    continuation_leaf = pytree.Leaf(token.BACKSLASH, '\\', prefix=before_continuation)
                    parent.insert_child(index, continuation_leaf)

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
"""YAPF.

YAPF uses the algorithm in clang-format to figure out the "best" formatting for
Python code. It looks at the program as a series of "unwrappable lines" ---
i.e., lines which, if there were no column limit, we would place all tokens on
that line. It then uses a priority queue to figure out what the best formatting
is --- i.e., the formatting with the least penalty.

It differs from tools like autopep8 and pep8ify in that it doesn't just look for
violations of the style guide, but looks at the module as a whole, making
formatting decisions based on what's the best format for each line.

If no filenames are specified, YAPF reads the code from stdin.
"""

import argparse
import logging
import sys

from yapf.yapflib import file_resources
from yapf.yapflib import py3compat
from yapf.yapflib import yapf_api

__version__ = '0.1.4'


def main(argv):
    """Main program.

  Arguments:
    argv: command-line arguments, such as sys.argv (including the program name
      in argv[0]).

  Returns:
    0 if there were no errors, non-zero otherwise.
  """
    parser = argparse.ArgumentParser(
        description='A tool to format Python code.',
        prog='yapf')
    parser.add_argument(
        '--version',
        action='version',
        version=__version__)
    parser.add_argument(
        'files',
        nargs='*',
        help='reads from stdin when no files are specified.')
    parser.add_argument(
        '-d', '--diff',
        action='store_true',
        help='print the diff for the fixed source')
    parser.add_argument(
        '-i', '--in-place',
        action='store_true',
        help='make changes to files in place')
    parser.add_argument(
        '-l', '--lines',
        metavar='START-END',
        action='append',
        default=None,
        help='range of lines to reformat, one-based')
    parser.add_argument(
        '-s', '--style',
        action='store',
        help='formatting style to be used')
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='verbose logging')

    args = parser.parse_args(argv[1:])

    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    lines = None
    if args.lines:
        lines = _GetLines(args.lines)

    if not args.files:
        # Read from stdin
        original_source = py3compat.STDIN.read()
        reformatted_source = yapf_api.FormatCode(
            original_source,
            style_config=args.style,
            lines=lines,
            print_diff=args.diff)
        if reformatted_source is not None:
            py3compat.STDOUT.write(reformatted_source)
    else:
        # Format files
        FormatFiles(args.files, lines,
                    style_config=args.style,
                    in_place=args.in_place,
                    print_diff=args.diff)

    return 0


def FormatFiles(filenames, lines,
                style_config=None,
                in_place=False,
                print_diff=False,
                verify=True):
  """Format a list of files.

  Arguments:
    filenames: (list of unicode) A list of files to reformat.
    lines: (list of tuples of integers) A list of tuples of lines, [start, end],
      that we want to format. The lines are 1-based indexed. This argument
      overrides the 'args.lines'. It can be used by third-party code (e.g.,
      IDEs) when reformatting a snippet of code.
    style_config: (string) Style name or file path.
    in_place: (bool) Modify the files in place.
    print_diff: (bool) Instead of returning the reformatted source, return a
      diff that turns the formatted source into reformatter source.
    verify: (bool) True if reformatted code should be verified for syntax.
  """
  for filename in filenames:
    logging.info('Reformatting %s', filename)
    reformatted_code = yapf_api.FormatFile(filename,
                                           style_config=style_config,
                                           lines=lines,
                                           print_diff=print_diff,
                                           verify=verify)
    if reformatted_code is not None:
      file_resources.WriteReformattedCode(filename, reformatted_code, in_place)


def _GetLines(line_strings):
  """Parses the start and end lines from a line string like 'start-end'.

  Arguments:
    line_strings: (array of string) A list of strings representing a line
      range like 'start-end'.

  Returns:
    A list of tuples of the start and end line numbers.

  Raises:
    ValueError: If the line string failed to parse or was an invalid line range.
  """
  lines = []
  for line_string in line_strings:
    # The 'list' here is needed by Python 3.
    line = list(map(int, line_string.split('-', 1)))
    if line[0] < 1:
      raise ValueError('invalid start of line range: %r' % line)
    if line[0] > line[1]:
      raise ValueError('end comes before start in line range: %r', line)
    lines.append(tuple(line))
  return lines


def run_main():  # pylint: disable=invalid-name
  sys.exit(main(sys.argv))


if __name__ == '__main__':
  run_main()

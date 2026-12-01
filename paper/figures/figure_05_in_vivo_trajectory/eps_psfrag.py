from __future__ import absolute_import, division, print_function
import argparse
import os
import re
import string
GLYPH = {'space': ' ', 'period': '.', 'comma': ',', 'hyphen': '-', 'minus': '-', 'plus': '+', 'equal': '=', 'percent': '%', 'parenleft': '(', 'parenright': ')', 'bracketleft': '[', 'bracketright': ']', 'slash': '/', 'colon': ':', 'semicolon': ';', 'underscore': '_', 'asterisk': '*', 'numbersign': '#', 'ampersand': '&', 'question': '?', 'exclam': '!', 'quotesingle': "'", 'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'less': '<', 'greater': '>', 'bar': '|', 'at': '@', 'dollar': '$', 'braceleft': '{', 'braceright': '}', 'backslash': '\\', 'asciitilde': '~', 'asciicircum': '^', 'grave': '`', 'quotedbl': '"'}
GLYPH.update({c: c for c in string.ascii_letters})
BLOCK = re.compile('(?P<head>gsave\\s*\\n\\s*\\n?(?P<tx>[-\\d.]+)\\s+(?P<ty>[-\\d.]+)\\s+translate\\s*\\n(?P<rot>[-\\d.]+)\\s+rotate\\s*\\n)(?P<glyphs>(?:\\s*[-\\d.]+\\s+0\\s+m\\s+/[A-Za-z0-9_.]+\\s+glyphshow\\s*\\n)+)(?P<tail>grestore)')
GLYPHLINE = re.compile('[-\\d.]+\\s+0\\s+m\\s+/([A-Za-z0-9_.]+)\\s+glyphshow')

def escape(s):
    return s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

def convert(src):
    found = []

    def repl(m):
        names = GLYPHLINE.findall(m.group('glyphs'))
        chars = [GLYPH.get(n) for n in names]
        if any((c is None for c in chars)):
            return m.group(0)
        text = ''.join(chars)
        found.append(text)
        return '{}0 0 moveto\n({}) show\n{}'.format(m.group('head'), escape(text), m.group('tail'))
    return (BLOCK.sub(repl, src), found)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('eps')
    ap.add_argument('--out', default=None, help='default: rewrite the input in place')
    args = ap.parse_args()
    src = open(args.eps, 'r', encoding='latin-1').read()
    if 'glyphshow' not in src:
        raise SystemExit('{}: no glyphshow found -- already converted, or not a matplotlib EPS'.format(os.path.basename(args.eps)))
    out, found = convert(src)
    left = out.count('glyphshow')
    dst = args.out or args.eps
    open(dst, 'w', encoding='latin-1').write(out)
    uniq = sorted(set(found))
    dupes = sorted({t for t in uniq if found.count(t) > 1})
    print('{} -> {}'.format(os.path.basename(args.eps), os.path.basename(dst)))
    print('  text objects converted : {}'.format(len(found)))
    print('  distinct tags          : {}'.format(len(uniq)))
    print('  glyph runs left behind : {}{}'.format(left, '  <- unmapped glyphs; those labels are NOT psfrag-matchable' if left else ''))
    if dupes:
        print('  WARNING -- these tags appear more than once, so one \\psfrag replaces every')
        print('             occurrence. Make them unique in the figure: {}'.format(', '.join((repr(d) for d in dupes))))
    print('\n% ---- paste before \\includegraphics, with \\usepackage{psfrag} ----')
    print('% compile with:  latex -> dvips -> ps2pdf   (psfrag does NOT work under pdflatex)')
    for t in uniq:
        print('\\psfrag{%s}[lc][lc][1][0]{%s}' % (t, t))
if __name__ == '__main__':
    main()

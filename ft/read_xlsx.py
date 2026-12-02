"""Reads an .xlsx workbook as plain data (sheet XML inside the zip; no macros, no formulas evaluated). read_xlsx(path) -> {sheet: [ {column letter: value} ]}"""
import re, zipfile, xml.etree.ElementTree as ET

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def read_xlsx(path):
    z = zipfile.ZipFile(path)
    ss = [''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', NS)] if 'xl/sharedStrings.xml' in z.namelist() else []
    names = [s.get('name') for s in ET.fromstring(z.read('xl/workbook.xml')).find('m:sheets', NS)]
    out = {}
    for i, nm in enumerate(names, 1):
        rows = []
        for r in ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml')).iter('{%s}row' % NS['m']):
            row = {}
            for c in r.findall('m:c', NS):
                v = c.find('m:v', NS); is_ = c.find('m:is', NS)
                if c.get('t') == 's' and v is not None:
                    val = ss[int(v.text)]
                elif is_ is not None:
                    val = ''.join(is_.itertext())
                else:
                    val = v.text if v is not None else ''
                row[re.sub(r'\d', '', c.get('r'))] = val
            rows.append(row)
        out[nm] = rows
    return out

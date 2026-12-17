import pandas as pd
import xlsxwriter

df = pd.read_csv('outputs/alerts.csv')
n = len(df)
cols = list(df.columns)

wb = xlsxwriter.Workbook('excel/alerts_report.xlsx')
ws = wb.add_worksheet('Alerts')
sm = wb.add_worksheet('Summary')

head = wb.add_format({'bold': True, 'font_color': 'white',
                      'bg_color': '#1F4E79', 'border': 1})
money = wb.add_format({'num_format': '#,##0'})
score = wb.add_format({'num_format': '0.0000'})
bold = wb.add_format({'bold': True})

# ---- Alerts sheet ----
ws.write_row(0, 0, cols, head)
for r, row in enumerate(df.values.tolist(), start=1):
    ws.write_row(r, 0, row)
ws.set_column('A:A', 24)
ws.set_column('C:C', 11)
ws.set_column('D:D', 16, money)
ws.set_column('E:F', 16)
ws.set_column('G:G', 12, score)
ws.set_column('H:I', 13)
ws.freeze_panes(1, 0)
ws.autofilter(0, 0, n, len(cols) - 1)

# Color the risk band column (column H)
for text, color in [('HIGH', '#FFC7CE'), ('MEDIUM', '#FFEB9C'), ('LOW', '#DDEBF7')]:
    ws.conditional_format(1, 7, n, 7, {
        'type': 'cell', 'criteria': '==', 'value': '"%s"' % text,
        'format': wb.add_format({'bg_color': color})})

# ---- Summary sheet (live Excel formulas) ----
sm.write_row(0, 0, ['Type', 'HIGH', 'MEDIUM', 'LOW', 'Total alerts', 'Total amount'], head)
types = ['TRANSFER', 'CASH_OUT']
for i, t in enumerate(types, start=1):
    row = i + 1  # Excel row number
    sm.write(i, 0, t)
    for j, letter in enumerate(['B', 'C', 'D'], start=1):
        sm.write_formula(
            i, j, '=COUNTIFS(Alerts!$C:$C,$A%d,Alerts!$H:$H,%s$1)' % (row, letter))
    sm.write_formula(i, 4, '=SUM(B%d:D%d)' % (row, row))
    sm.write_formula(i, 5, '=SUMIFS(Alerts!$D:$D,Alerts!$C:$C,$A%d)' % row, money)

sm.write(3, 0, 'Total', bold)
for j, letter in enumerate(['B', 'C', 'D', 'E', 'F'], start=1):
    sm.write_formula(3, j, '=SUM(%s2:%s3)' % (letter, letter), money if letter == 'F' else None)
sm.set_column('A:A', 14)
sm.set_column('B:E', 13)
sm.set_column('F:F', 20)

chart = wb.add_chart({'type': 'column', 'subtype': 'stacked'})
for j in range(1, 4):
    chart.add_series({
        'name': ['Summary', 0, j],
        'categories': ['Summary', 1, 0, 2, 0],
        'values': ['Summary', 1, j, 2, j],
    })
chart.set_title({'name': 'Alerts by transaction type and risk band'})
chart.set_size({'width': 520, 'height': 320})
sm.insert_chart('H2', chart)

wb.close()
print('report saved: excel/alerts_report.xlsx')
print(df.groupby(['type', 'model_flag']).size().to_string())
"""The line-item labels of the 300 largest stocks, with how many of them carry each.

Labels only, no values. Each line is ``statement_type|line_item|stocks_carrying_it``,
read from ``financial_statements`` once, so the catalogue test can check the curated
catalogue against a fixed sample without a database.
"""

from __future__ import annotations

SAMPLE_STOCKS = 300

LABEL_LINES = """\
balance_sheet|Cash And Cash Equivalents|300
balance_sheet|Common Stock Equity|300
balance_sheet|Net PPE|300
balance_sheet|Net Tangible Assets|300
balance_sheet|Ordinary Shares Number|300
balance_sheet|Share Issued|300
balance_sheet|Stockholders Equity|300
balance_sheet|Tangible Book Value|300
balance_sheet|Total Assets|300
balance_sheet|Total Equity Gross Minority Interest|300
balance_sheet|Total Liabilities Net Minority Interest|300
balance_sheet|Capital Stock|299
balance_sheet|Common Stock|299
balance_sheet|Invested Capital|299
balance_sheet|Retained Earnings|299
balance_sheet|Total Capitalization|299
balance_sheet|Goodwill And Other Intangible Assets|298
balance_sheet|Investmentin Financial Assets|296
balance_sheet|Payables|296
balance_sheet|Total Debt|294
balance_sheet|Long Term Debt And Capital Lease Obligation|292
balance_sheet|Treasury Shares Number|290
balance_sheet|Additional Paid In Capital|288
balance_sheet|Total Tax Payable|288
balance_sheet|Available For Sale Securities|285
balance_sheet|Cash Cash Equivalents And Short Term Investments|276
balance_sheet|Gross PPE|275
balance_sheet|Other Intangible Assets|274
balance_sheet|Other Properties|274
balance_sheet|Accounts Receivable|273
balance_sheet|Accounts Payable|268
balance_sheet|Non Current Deferred Taxes Assets|265
balance_sheet|Current Assets|263
balance_sheet|Current Liabilities|263
balance_sheet|Other Non Current Assets|263
balance_sheet|Total Non Current Assets|263
balance_sheet|Total Non Current Liabilities Net Minority Interest|263
balance_sheet|Working Capital|263
balance_sheet|Other Current Liabilities|260
balance_sheet|Other Current Assets|259
balance_sheet|Treasury Stock|258
balance_sheet|Current Debt And Capital Lease Obligation|256
balance_sheet|Other Non Current Liabilities|256
balance_sheet|Inventory|253
balance_sheet|Minority Interest|252
balance_sheet|Long Term Debt|250
balance_sheet|Non Current Pension And Other Postretirement Benefit Plans|248
balance_sheet|Other Short Term Investments|248
balance_sheet|Current Debt|245
balance_sheet|Non Current Deferred Taxes Liabilities|243
balance_sheet|Construction In Progress|236
balance_sheet|Buildings And Improvements|235
balance_sheet|Land And Improvements|232
balance_sheet|Long Term Equity Investment|232
balance_sheet|Machinery Furniture Equipment|232
balance_sheet|Other Equity Interest|231
balance_sheet|Capital Lease Obligations|219
balance_sheet|Long Term Capital Lease Obligation|217
balance_sheet|Long Term Provisions|216
balance_sheet|Accumulated Depreciation|215
balance_sheet|Goodwill|215
balance_sheet|Gross Accounts Receivable|215
balance_sheet|Properties|212
balance_sheet|Current Provisions|208
balance_sheet|Other Payable|208
balance_sheet|Other Receivables|206
balance_sheet|Net Debt|205
balance_sheet|Current Capital Lease Obligation|204
balance_sheet|Defined Pension Benefit|199
balance_sheet|Prepaid Assets|199
balance_sheet|Finished Goods|183
balance_sheet|Financial Assets Designatedas Fair Value Through Profitor Loss Total|176
balance_sheet|Raw Materials|173
balance_sheet|Cash Equivalents|171
balance_sheet|Tradeand Other Payables Non Current|158
balance_sheet|Non Current Prepaid Assets|157
balance_sheet|Work In Process|154
balance_sheet|Investment Properties|153
balance_sheet|Allowance For Doubtful Accounts Receivable|151
balance_sheet|Other Inventories|147
balance_sheet|Investmentsin Associatesat Cost|146
balance_sheet|Cash Financial|145
balance_sheet|Non Current Deferred Revenue|138
balance_sheet|Inventories Adjustments Allowances|134
balance_sheet|Assets Held For Sale Current|129
balance_sheet|Derivative Product Liabilities|128
balance_sheet|Hedging Assets Current|124
balance_sheet|Financial Assets|104
balance_sheet|Non Current Accrued Expenses|91
balance_sheet|Dividends Payable|90
balance_sheet|Other Investments|89
balance_sheet|Preferred Shares Number|83
balance_sheet|Pensionand Other Post Retirement Benefit Plans Current|66
balance_sheet|Investments In Other Ventures Under Equity Method|64
balance_sheet|Investmentsin Joint Venturesat Cost|64
balance_sheet|Preferred Stock|58
balance_sheet|Preferred Stock Equity|56
balance_sheet|Taxes Receivable|46
balance_sheet|Investments And Advances|45
balance_sheet|Net Loan|37
balance_sheet|Fixed Assets Revaluation Reserve|28
balance_sheet|Receivables|25
balance_sheet|Cash Cash Equivalents And Federal Funds Sold|24
balance_sheet|Investmentsin Subsidiariesat Cost|15
balance_sheet|Held To Maturity Securities|12
balance_sheet|Non Current Deferred Assets|11
balance_sheet|Preferred Securities Outside Stock Equity|11
balance_sheet|Receivables Adjustments Allowances|10
balance_sheet|Trading Securities|10
balance_sheet|Gains Losses Not Affecting Retained Earnings|9
balance_sheet|Payables And Accrued Expenses|9
balance_sheet|Current Accrued Expenses|8
balance_sheet|Current Deferred Liabilities|8
balance_sheet|Current Deferred Revenue|8
balance_sheet|Income Tax Payable|7
balance_sheet|Other Current Borrowings|7
balance_sheet|Other Equity Adjustments|7
balance_sheet|Non Current Deferred Liabilities|6
balance_sheet|Leases|5
balance_sheet|Restricted Cash|5
balance_sheet|Current Deferred Assets|3
balance_sheet|Non Current Accounts Receivable|3
balance_sheet|Commercial Paper|2
balance_sheet|Current Deferred Taxes Liabilities|1
balance_sheet|Current Notes Payable|1
balance_sheet|Duefrom Related Parties Current|1
balance_sheet|Dueto Related Parties Current|1
balance_sheet|Employee Benefits|1
balance_sheet|Interest Payable|1
cashflow|Beginning Cash Position|300
cashflow|Change In Working Capital|300
cashflow|Changes In Cash|300
cashflow|End Cash Position|300
cashflow|Financing Cash Flow|300
cashflow|Free Cash Flow|300
cashflow|Investing Cash Flow|300
cashflow|Net Income From Continuing Operations|300
cashflow|Operating Cash Flow|300
cashflow|Other Non Cash Items|299
cashflow|Depreciation And Amortization|298
cashflow|Capital Expenditure|297
cashflow|Depreciation|296
cashflow|Net Investment Purchase And Sale|296
cashflow|Net PPE Purchase And Sale|295
cashflow|Purchase Of PPE|295
cashflow|Net Other Financing Charges|294
cashflow|Purchase Of Investment|294
cashflow|Effect Of Exchange Rate Changes|293
cashflow|Net Other Investing Changes|291
cashflow|Sale Of Investment|291
cashflow|Taxes Refund Paid|286
cashflow|Net Issuance Payments Of Debt|282
cashflow|Sale Of PPE|277
cashflow|Repayment Of Debt|276
cashflow|Change In Receivables|274
cashflow|Cash Dividends Paid|273
cashflow|Issuance Of Debt|271
cashflow|Net Business Purchase And Sale|271
cashflow|Change In Payable|268
cashflow|Change In Other Current Assets|267
cashflow|Net Long Term Debt Issuance|267
cashflow|Interest Received Cfo|258
cashflow|Long Term Debt Issuance|258
cashflow|Purchase Of Business|258
cashflow|Interest Paid Cfo|250
cashflow|Net Common Stock Issuance|250
cashflow|Net Intangibles Purchase And Sale|250
cashflow|Purchase Of Intangibles|249
cashflow|Change In Inventory|248
cashflow|Long Term Debt Payments|248
cashflow|Gain Loss On Investment Securities|244
cashflow|Gain Loss On Sale Of PPE|239
cashflow|Other Cash Adjustment Outside Changein Cash|226
cashflow|Sale Of Business|226
cashflow|Change In Other Current Liabilities|223
cashflow|Net Short Term Debt Issuance|217
cashflow|Net Foreign Currency Exchange Gain Loss|209
cashflow|Common Stock Payments|204
cashflow|Repurchase Of Capital Stock|204
cashflow|Deferred Tax|201
cashflow|Provisionand Write Offof Assets|199
cashflow|Amortization Cash Flow|197
cashflow|Pension And Employee Benefit Expense|184
cashflow|Sale Of Intangibles|177
cashflow|Dividend Received Cfo|168
cashflow|Issuance Of Capital Stock|160
cashflow|Common Stock Issuance|159
cashflow|Short Term Debt Payments|146
cashflow|Short Term Debt Issuance|138
cashflow|Common Stock Dividend Paid|109
cashflow|Net Investment Properties Purchase And Sale|103
cashflow|Stock Based Compensation|92
cashflow|Purchase Of Investment Properties|89
cashflow|Change In Prepaid Assets|87
cashflow|Sale Of Investment Properties|75
cashflow|Change In Accrued Expense|71
cashflow|Gain Loss On Sale Of Business|47
cashflow|Other Cash Adjustment Inside Changein Cash|43
cashflow|Interest Paid Cff|39
cashflow|Dividends Received Cfi|34
cashflow|Interest Received Cfi|29
cashflow|Net Preferred Stock Issuance|17
cashflow|Preferred Stock Issuance|15
cashflow|Capital Expenditure Reported|12
cashflow|Cash Flow From Continuing Financing Activities|9
cashflow|Cash Flow From Continuing Investing Activities|9
cashflow|Cash Flow From Continuing Operating Activities|9
cashflow|Change In Payables And Accrued Expense|9
cashflow|Changes In Account Receivables|9
cashflow|Depreciation Amortization Depletion|9
cashflow|Change In Account Payable|8
cashflow|Change In Other Working Capital|8
cashflow|Deferred Income Tax|8
cashflow|Cash Flowsfromusedin Operating Activities Direct|7
cashflow|Classesof Cash Payments|7
cashflow|Classesof Cash Receiptsfrom Operating Activities|7
cashflow|Operating Gains Losses|7
cashflow|Other Cash Paymentsfrom Operating Activities|7
cashflow|Other Cash Receiptsfrom Operating Activities|7
cashflow|Paymentson Behalfof Employees|7
cashflow|Dividend Paid Cfo|6
cashflow|Income Tax Paid Supplemental Data|6
cashflow|Change In Income Tax Payable|4
cashflow|Change In Tax Payable|4
cashflow|Interest Paid Supplemental Data|4
cashflow|Amortization Of Intangibles|3
cashflow|Asset Impairment Charge|3
cashflow|Paymentsto Suppliersfor Goodsand Services|3
cashflow|Preferred Stock Payments|3
cashflow|Proceeds From Stock Option Exercised|3
cashflow|Receiptsfrom Customers|3
cashflow|Taxes Refund Paid Direct|3
cashflow|Earnings Losses From Equity Investments|2
cashflow|Unrealized Gain Loss On Investment Securities|1
income_statement|Basic Average Shares|300
income_statement|Basic EPS|300
income_statement|Diluted Average Shares|300
income_statement|Diluted EPS|300
income_statement|Net Income|300
income_statement|Net Income Common Stockholders|300
income_statement|Net Income Continuous Operations|300
income_statement|Net Income From Continuing And Discontinued Operation|300
income_statement|Net Income From Continuing Operation Net Minority Interest|300
income_statement|Net Income Including Noncontrolling Interests|300
income_statement|Normalized Income|300
income_statement|Operating Revenue|300
income_statement|Pretax Income|300
income_statement|Tax Effect Of Unusual Items|300
income_statement|Tax Rate For Calcs|300
income_statement|Total Revenue|300
income_statement|Reconciled Depreciation|299
income_statement|Tax Provision|299
income_statement|Net Interest Income|298
income_statement|Interest Income|297
income_statement|Interest Expense|293
income_statement|Operating Expense|285
income_statement|EBIT|276
income_statement|Total Expenses|276
income_statement|Net Non Operating Interest Income Expense|275
income_statement|Interest Expense Non Operating|270
income_statement|Selling General And Administration|270
income_statement|Total Unusual Items|267
income_statement|Total Unusual Items Excluding Goodwill|267
income_statement|EBITDA|263
income_statement|Gross Profit|263
income_statement|Normalized EBITDA|263
income_statement|Operating Income|263
income_statement|General And Administrative Expense|262
income_statement|Interest Income Non Operating|262
income_statement|Special Income Charges|261
income_statement|Cost Of Revenue|256
income_statement|Reconciled Cost Of Revenue|256
income_statement|Minority Interests|255
income_statement|Total Operating Income As Reported|255
income_statement|Other Operating Expenses|249
income_statement|Other Special Charges|241
income_statement|Other Non Operating Income Expenses|239
income_statement|Write Off|215
income_statement|Selling And Marketing Expense|199
income_statement|Depreciation And Amortization In Income Statement|193
income_statement|Depreciation Income Statement|191
income_statement|Total Other Finance Cost|168
income_statement|Impairment Of Capital Assets|165
income_statement|Amortization|160
income_statement|Rent And Landing Fees|149
income_statement|Research And Development|147
income_statement|Rent Expense Supplemental|133
income_statement|Diluted NI Availto Com Stockholders|121
income_statement|Otherunder Preferred Stock Dividend|106
income_statement|Net Income Discontinuous Operations|66
income_statement|Restructuring And Mergern Acquisition|34
income_statement|Gain On Sale Of Security|27
income_statement|Other Income Expense|22
income_statement|Net Policyholder Benefits And Claims|13
income_statement|Insurance And Claims|8
income_statement|Other Gand A|6
income_statement|Average Dilution Earnings|5
income_statement|Earnings From Equity Interest|4
income_statement|Other Taxes|2
income_statement|Preferred Stock Dividends|2
income_statement|Salaries And Wages|2
income_statement|Depreciation Amortization Depletion Income Statement|1
income_statement|Earnings From Equity Interest Net Of Tax|1
income_statement|Gain On Sale Of Ppe|1
valuation_measures|Enterprise Value/Revenue|300
valuation_measures|Market Cap|300
valuation_measures|Price/Book|300
valuation_measures|Price/Sales|300
valuation_measures|Trailing P/E|294
valuation_measures|Enterprise Value|276
valuation_measures|Enterprise Value/EBITDA|262
valuation_measures|Forward P/E|175
valuation_measures|PEG Ratio (5yr expected)|106
"""

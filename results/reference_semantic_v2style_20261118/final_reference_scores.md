# Reference semantic mapping scores

- Not identical to recovered V2 lexical scoring.
- One fixed reference work/dependency graph per packet; no maximum-score reference shopping.
- Different artifacts sharing an endpoint pair count as duplicate predicted edges, subsequent copies FP.
- Empty denominator F1=0.
- native_available has unequal available denominators 41/42; content recovery is explicitly non-native; zero-filled42 is sensitivity only.
- Method hit means frozen accept_methods membership, not separate broad semantic applicability.

|Branch|Model|n scored/total|Work F1|Dependency F1|Legal gate W/D|Accept gate W/D|
|---|---|---|---|---|---|---|
|native_available|base|41/42|0.35573153|0.09434305|0.00000000/0.00000000|0.00000000/0.00000000|
|native_available|adapter|42/42|0.48484505|0.22539656|0.48484505/0.22539656|0.27859033/0.15568360|
|content_recovery|base|42/42|0.36086718|0.09209678|0.00000000/0.00000000|0.00000000/0.00000000|
|content_recovery|adapter|42/42|0.48484505|0.22539656|0.48484505/0.22539656|0.27859033/0.15568360|
|native_failure_zero_sensitivity|base|42/42|0.34726173|0.09209678|0.00000000/0.00000000|0.00000000/0.00000000|
|native_failure_zero_sensitivity|adapter|42/42|0.48484505|0.22539656|0.48484505/0.22539656|0.27859033/0.15568360|

Method accept hit: base 0/42; adapter 23/42.
Adjudication: remove two, add one; disputed PBSE match retained with separately stored deletion sensitivity.
Full group denominators, original quotes in cross reviews, final mappings, recovery edit, source hashes and per-answer counts in JSON.

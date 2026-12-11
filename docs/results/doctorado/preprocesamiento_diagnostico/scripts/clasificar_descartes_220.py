import os, sys, json
sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'docs/results/doctorado/preprocesamiento_diagnostico/scripts')
import investigar_causa_descarte as icd
from config.paths import RAW_IMAGES_DIR
R='docs/results/doctorado/preprocesamiento_diagnostico/results_json/'
summ=json.load(open(R+'causa_descarte_produccion.json'))
p10=summ['control_ok']['contraste_std']['p10']
files=sorted(json.load(open('data/images/crop_fallbacks.json')))
out=[]
for fn in files:
    s=icd.image_stats(os.path.join(RAW_IMAGES_DIR,fn))
    lc=s['contraste_std']<p10; fr=bool(s['franja_de_borde'])
    g='ambas' if lc and fr else 'contraste' if lc else 'franja' if fr else 'sin_causa'
    out.append({'file':fn,'contraste_std':round(float(s['contraste_std']),2),'otsu_separabilidad':round(float(s['otsu_separabilidad']),3),'bajo_contraste':lc,'franja_de_borde':fr,'grupo':g})
from collections import Counter
c=Counter(o['grupo'] for o in out); print(c, 'umbral',p10)
print('sin_causa coincide:', sorted(o['file'] for o in out if o['grupo']=='sin_causa')==sorted(summ['sin_causa_identificada']['archivos']))
json.dump({'umbral_contraste_p10_control':p10,'conteo':dict(c),'imagenes':out},open(R+'clasificacion_220_descartes.json','w'),indent=1,ensure_ascii=False)

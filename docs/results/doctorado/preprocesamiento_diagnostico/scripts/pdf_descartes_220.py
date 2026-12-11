import os, sys, json
sys.path.insert(0, os.getcwd())
import cv2, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from config.paths import RAW_IMAGES_DIR
B='docs/results/doctorado/preprocesamiento_diagnostico/'
d=json.load(open(B+'results_json/clasificacion_220_descartes.json'))
ims=d['imagenes']; th=d['umbral_contraste_p10_control']
G=[('contraste','Solo contraste bajo','Contraste global por debajo del p10 del grupo control (std < %.1f): Otsu no separa la mano del fondo.'%th),
   ('franja','Solo franja negra de la placa','El contorno más grande es una franja de borde negro (aspecto > 4:1, cubre > 85% de un lado), no la mano.'),
   ('ambas','Ambas causas','Contraste bajo y franja negra de la placa a la vez.'),
   ('sin_causa','Sin causa identificada','No cumple ninguno de los dos criterios; pendiente de revisar.')]
cnt={g:sum(1 for i in ims if i['grupo']==g) for g,_,_ in G}
with PdfPages(B+'fallos_recorte_220.pdf') as pdf:
    f=plt.figure(figsize=(11.69,8.27)); f.text(0.06,0.88,'Imágenes con recorte fallido tras las correcciones',fontsize=22,weight='bold')
    f.text(0.06,0.83,'220 de 12,811 imágenes (1.7%) en data/images/crop_fallbacks.json · corrida de producción (job SLURM 560591)',fontsize=11,color='#444')
    y=0.72
    for g,t,desc in G:
        f.text(0.06,y,f'{t}',fontsize=15,weight='bold'); f.text(0.62,y,f'{cnt[g]}  ({100*cnt[g]/220:.1f}%)',fontsize=15)
        f.text(0.06,y-0.035,desc,fontsize=10,color='#444'); y-=0.11
    f.text(0.06,y-0.01,f'Contraste bajo (con o sin franja): {cnt["contraste"]+cnt["ambas"]} · Franja (con o sin contraste bajo): {cnt["franja"]+cnt["ambas"]} · Al menos una causa: {220-cnt["sin_causa"]} (90.9%)',fontsize=11)
    f.text(0.06,0.06,'Cada miniatura muestra la radiografía original (raw), con su ID y el contraste global (std).\nClasificación: results_json/clasificacion_220_descartes.json; criterios del hallazgo 7 de diagnostico.md.',fontsize=9,color='#666')
    pdf.savefig(f); plt.close(f)
    R,C=4,6
    for g,t,desc in G:
        sel=sorted([i for i in ims if i['grupo']==g],key=lambda i:i['contraste_std'])
        pages=[sel[k:k+R*C] for k in range(0,len(sel),R*C)]
        for pi,chunk in enumerate(pages):
            f,ax=plt.subplots(R,C,figsize=(11.69,8.27))
            f.suptitle(f'{t} · {len(sel)} imágenes · página {pi+1} de {len(pages)}',fontsize=14,weight='bold',x=0.03,ha='left')
            for a in ax.flat: a.axis('off')
            for a,i in zip(ax.flat,chunk):
                im=cv2.imread(os.path.join(RAW_IMAGES_DIR,i['file']),cv2.IMREAD_GRAYSCALE)
                h,w=im.shape; s=320/max(h,w); im=cv2.resize(im,(int(w*s),int(h*s)),interpolation=cv2.INTER_AREA)
                a.imshow(im,cmap='gray',vmin=0,vmax=255); a.set_title(f"{i['file'][:-4]} · std {i['contraste_std']:.1f}",fontsize=9)
            f.tight_layout(rect=(0,0,1,0.95)); pdf.savefig(f); plt.close(f)
print('ok')

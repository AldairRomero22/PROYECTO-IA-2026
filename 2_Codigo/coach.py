import json
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque

URL = 'https://api.anthropic.com/v1/messages'
MODELO_POR_DEFECTO = 'claude-haiku-5-5'
LIMITE_POR_IP = 5
VENTANA = 3600
LIMITE_DIARIO = int(os.environ.get('COACH_LIMITE_DIARIO', '150'))
SISTEMA = ('Eres un orientador de carrera para estudiantes universitarios de Perú. '
           'Responde siempre en español, con un tono cercano y motivador, y solo con un JSON válido, sin texto adicional. '
           'Propón acciones concretas, realistas y gratuitas o de bajo costo. '
           'No inventes cifras, precios, fechas ni porcentajes de examen, no prometas que conseguirá empleo '
           'y recomienda confirmar los requisitos en la página oficial de la certificación.')
FORMATO = ('Devuelve exactamente este JSON: {"resumen": "2 a 3 oraciones sobre por qué esta certificación le conviene y cómo encaja con su perfil", '
           '"semanas": [{"foco": "tema de la semana", "acciones": ["acción concreta", "acción concreta"]}], '
           '"cierre": "una frase final de ánimo"}. Incluye exactamente {n} semanas con 2 o 3 acciones cada una. '
           'Empieza por los fundamentos y refuerza antes lo que su perfil tiene más débil; usa recursos gratuitos oficiales '
           'del emisor y de la comunidad, incluye práctica y deja la última semana para simulacros y repaso del examen.')

_por_ip = defaultdict(deque)
_dia = {'fecha': '', 'usos': 0}


def disponible():
    return bool(os.environ.get('ANTHROPIC_API_KEY'))


def permitir(ip):
    ahora = time.time()
    cola = _por_ip[ip]
    while cola and ahora - cola[0] > VENTANA:
        cola.popleft()
    hoy = time.strftime('%Y-%m-%d')
    if _dia['fecha'] != hoy:
        _dia.update(fecha=hoy, usos=0)
    if len(cola) >= LIMITE_POR_IP or _dia['usos'] >= LIMITE_DIARIO:
        return False
    cola.append(ahora)
    _dia['usos'] += 1
    return True


def instrucciones(resultado, carrera, certificacion, horas, semanas):
    variables = '\n'.join(f"- {f['variable']}: {f['estudiante']} (promedio de la clase Alta: {f['High']})"
                          for f in resultado['comparacion'])
    return (f"Carrera: {carrera}\nCertificación elegida: {certificacion['nombre']} ({certificacion['emisor']}), "
            f"nivel {certificacion['nivel']}\nTiempo disponible: {horas} horas por semana durante {semanas} semanas\n"
            f"Nivel de competitividad laboral actual: {resultado['nivel']}\nVariables del estudiante:\n{variables}\n\n"
            + FORMATO.replace('{n}', str(semanas)))


def llamar(texto):
    cuerpo = json.dumps({'model': os.environ.get('ANTHROPIC_MODEL', MODELO_POR_DEFECTO), 'max_tokens': 4000,
                         'system': SISTEMA, 'messages': [{'role': 'user', 'content': texto}]}).encode()
    pedido = urllib.request.Request(URL, data=cuerpo, headers={
        'content-type': 'application/json', 'anthropic-version': '2023-06-01',
        'x-api-key': os.environ['ANTHROPIC_API_KEY'].strip()})
    try:
        with urllib.request.urlopen(pedido, timeout=90) as respuesta:
            bloques = json.load(respuesta)['content']
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'La API respondió {e.code}: {e.read().decode(errors="replace")[:300]}') from e
    return next(b['text'] for b in bloques if b.get('type') == 'text')


def generar(resultado, carrera, certificacion, horas, semanas):
    texto = llamar(instrucciones(resultado, carrera, certificacion, horas, semanas))
    datos = json.loads(texto[texto.index('{'):texto.rindex('}') + 1])
    plan = [{'foco': str(s['foco'])[:80], 'acciones': [str(a)[:240] for a in s['acciones'][:3]]}
            for s in datos['semanas'][:semanas]]
    if not plan or not all(s['acciones'] for s in plan):
        raise ValueError('Respuesta incompleta')
    return {'resumen': str(datos['resumen'])[:600], 'semanas': plan, 'cierre': str(datos.get('cierre', ''))[:240]}

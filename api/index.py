# Backend FastAPI + anastruct adaptado para Vercel Serverless Functions
# Localmente: uvicorn api.index:app --reload --port 8000
# Na Vercel:  rotas acessíveis em /api/...

from typing import List
from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from anastruct import SystemElements

app = FastAPI(
    title="Hub Estruturas — Motor anastruct v5",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()


class CargaPontual(BaseModel):
    x: float
    fy: float  # magnitude da carga vertical (tratada como para baixo)


class MomentoPontual(BaseModel):
    x: float
    mz: float  # kN.m


class VigaRequest(BaseModel):
    L: float
    L_balanco: float = 0.0
    q: float = 0.0
    q_tri: float = 0.0
    cargas_pontuais: List[CargaPontual] = []
    momentos_pontuais: List[MomentoPontual] = []
    tipo_apoio_a: str = "pino"
    tipo_apoio_b: str = "rolete"
    EI: float = 10000.0


class GerberRequest(BaseModel):
    L: float = 8.0
    x_rotula: float = 3.0
    x_apoio_b: float = 5.0
    q_principal: float = 0.0
    q_secundario: float = 0.0
    cargas_pontuais: List[CargaPontual] = []
    EI: float = 10000.0


class PorticoLRequest(BaseModel):
    h: float = 4.0
    L_viga: float = 3.0
    H_no_b: float = 10.0
    P_ponta_c: float = 15.0
    q_viga: float = 0.0
    EI: float = 10000.0


class TrelicaRequest(BaseModel):
    # Treliça triangular simétrica de 2 painéis na base:
    # Nós: A(0,0) [pino], B(L/2, 0), C(L, 0) [rolete], D(L/2, h) [topo]
    # Barras: 1=AB, 2=BC, 3=AD, 4=CD, 5=BD (montante central)
    L: float = 6.0
    h: float = 3.0
    P_topo: float = 30.0
    H_topo: float = 0.0
    P_base_b: float = 0.0
    EA: float = 15000.0


class ApoioElasticoRequest(BaseModel):
    L: float = 8.0
    x_mola: float = 4.0
    k_mola: float = 5000.0
    q: float = 10.0
    EI: float = 60000.0


def _extrair_reacoes(ss: SystemElements, node_ids: List[int]):
    reacoes = {}
    for nid in node_ids:
        if nid in ss.reaction_forces:
            rf = ss.reaction_forces[nid]
            reacoes[f"no_{nid}"] = {
                "Fx": round(float(rf.Fx), 3),
                "Fy": round(float(rf.Fy), 3),
                "Tz": round(float(rf.Tz), 3),
            }
    return reacoes


def _extrair_resumo_trechos(ss: SystemElements, total_elementos: int):
    trechos = []
    for el_id in range(1, total_elementos + 1):
        res = ss.get_element_results(element_id=el_id)
        trechos.append({
            "elemento": el_id,
            "N_max": round(float(max(res["axial"])), 3),
            "N_min": round(float(min(res["axial"])), 3),
            "V_max": round(float(max(res["shear"])), 3),
            "V_min": round(float(min(res["shear"])), 3),
            "M_max": round(float(max(res["moment"])), 3),
            "M_min": round(float(min(res["moment"])), 3),
        })
    return trechos


@router.get("/health")
def health():
    return {"status": "ok", "motor": "anastruct-v5"}


@router.post("/calcular/viga")
def calcular_viga(req: VigaRequest):
    if req.L <= 0:
        raise HTTPException(status_code=400, detail="O vão L deve ser maior que zero.")

    L_total = float(req.L) + max(0.0, float(req.L_balanco))
    ss = SystemElements(EI=req.EI)

    pontos = [0.0, float(req.L)]
    if req.L_balanco > 0:
        pontos.append(L_total)
    for c in req.cargas_pontuais:
        if 0.0 < c.x <= L_total:
            pontos.append(float(c.x))
    for m in req.momentos_pontuais:
        if 0.0 < m.x <= L_total:
            pontos.append(float(m.x))

    xs = sorted(set(pontos))

    for i in range(len(xs) - 1):
        ss.add_element(location=[[xs[i], 0], [xs[i + 1], 0]])

    nid_a = 1
    nid_b = xs.index(float(req.L)) + 1

    if req.tipo_apoio_a == "pino":
        ss.add_support_hinged(node_id=nid_a)
    elif req.tipo_apoio_a == "engaste":
        ss.add_support_fixed(node_id=nid_a)

    if req.tipo_apoio_b == "rolete":
        ss.add_support_roll(node_id=nid_b)
    elif req.tipo_apoio_b == "engaste":
        ss.add_support_fixed(node_id=nid_b)

    for i in range(len(xs) - 1):
        el_id = i + 1
        x_ini, x_fim = xs[i], xs[i + 1]
        q_i = -abs(req.q) if req.q != 0 else 0.0
        q_f = -abs(req.q) if req.q != 0 else 0.0

        if req.q_tri != 0 and x_fim <= float(req.L) + 1e-6:
            q_i += -abs(req.q_tri) * (x_ini / float(req.L))
            q_f += -abs(req.q_tri) * (x_fim / float(req.L))

        if q_i != 0 or q_f != 0:
            if abs(q_i - q_f) < 1e-6:
                ss.q_load(q=q_i, element_id=el_id)
            else:
                ss.q_load(q=[q_i, q_f], element_id=el_id)

    for c in req.cargas_pontuais:
        if float(c.x) in xs and c.fy != 0:
            nid = xs.index(float(c.x)) + 1
            ss.point_load(node_id=nid, Fy=-abs(c.fy))

    for m in req.momentos_pontuais:
        if float(m.x) in xs and m.mz != 0:
            nid = xs.index(float(m.x)) + 1
            ss.moment_load(node_id=nid, Ty=float(m.mz))

    ss.solve()
    return {
        "status": "ok",
        "tipo": "viga",
        "L_total": L_total,
        "nid_a": nid_a,
        "nid_b": nid_b,
        "reacoes": _extrair_reacoes(ss, [nid_a, nid_b]),
        "resumo_trechos": _extrair_resumo_trechos(ss, len(xs) - 1),
        "nos_x": xs,
    }


@router.post("/calcular/gerber")
def calcular_gerber(req: GerberRequest):
    if not (0 < req.x_rotula < req.x_apoio_b <= req.L):
        raise HTTPException(
            status_code=400,
            detail="Condição inválida: é necessário 0 < x_rotula < x_apoio_b <= L.",
        )

    ss = SystemElements(EI=req.EI)
    pontos = [0.0, float(req.x_rotula), float(req.x_apoio_b), float(req.L)]
    pontos += [float(c.x) for c in req.cargas_pontuais if 0.0 < c.x < req.L]
    xs = sorted(set(pontos))

    for i in range(len(xs) - 1):
        el_left_x = xs[i]
        el_right_x = xs[i + 1]
        if abs(el_right_x - req.x_rotula) < 1e-6:
            ss.add_element(location=[[el_left_x, 0], [el_right_x, 0]], spring={2: 0})
        else:
            ss.add_element(location=[[el_left_x, 0], [el_right_x, 0]])

    nid_a = xs.index(0.0) + 1
    nid_r = xs.index(float(req.x_rotula)) + 1
    nid_b = xs.index(float(req.x_apoio_b)) + 1

    ss.add_support_hinged(node_id=nid_a)
    ss.add_support_roll(node_id=nid_b)

    for i in range(len(xs) - 1):
        el_id = i + 1
        xm = 0.5 * (xs[i] + xs[i + 1])
        if xm < req.x_rotula and req.q_secundario != 0:
            ss.q_load(q=-abs(req.q_secundario), element_id=el_id)
        elif xm > req.x_rotula and req.q_principal != 0:
            ss.q_load(q=-abs(req.q_principal), element_id=el_id)

    for c in req.cargas_pontuais:
        if float(c.x) in xs and c.fy != 0:
            nid = xs.index(float(c.x)) + 1
            ss.point_load(node_id=nid, Fy=-abs(c.fy))

    ss.solve()
    return {
        "status": "ok",
        "tipo": "viga_gerber",
        "rotula_x": req.x_rotula,
        "no_rotula": nid_r,
        "reacoes": _extrair_reacoes(ss, [nid_a, nid_b]),
        "resumo_trechos": _extrair_resumo_trechos(ss, len(xs) - 1),
        "nos_x": xs,
    }


@router.post("/calcular/portico-l")
def calcular_portico_l(req: PorticoLRequest):
    if req.h <= 0 or req.L_viga <= 0:
        raise HTTPException(status_code=400, detail="Altura h e comprimento L_viga devem ser maiores que zero.")

    ss = SystemElements(EI=req.EI)
    ss.add_element(location=[[0, 0], [0, float(req.h)]])
    ss.add_element(location=[[0, float(req.h)], [float(req.L_viga), float(req.h)]])
    ss.add_support_fixed(node_id=1)

    if req.H_no_b != 0:
        ss.point_load(node_id=2, Fx=float(req.H_no_b))
    if req.P_ponta_c != 0:
        ss.point_load(node_id=3, Fy=-abs(req.P_ponta_c))
    if req.q_viga != 0:
        ss.q_load(q=-abs(req.q_viga), element_id=2)

    ss.solve()
    return {
        "status": "ok",
        "tipo": "portico_l",
        "reacoes": _extrair_reacoes(ss, [1]),
        "resumo_trechos": _extrair_resumo_trechos(ss, 2),
        "geometria": {
            "no_1_A": [0, 0],
            "no_2_B": [0, req.h],
            "no_3_C": [req.L_viga, req.h],
        },
    }


@router.post("/calcular/trelica")
def calcular_trelica(req: TrelicaRequest):
    if req.L <= 0 or req.h <= 0:
        raise HTTPException(status_code=400, detail="Vão L e altura h devem ser maiores que zero.")

    ss = SystemElements(EA=req.EA)
    mid = float(req.L) / 2.0
    h = float(req.h)

    ss.add_truss_element(location=[[0.0, 0.0], [mid, 0.0]])
    ss.add_truss_element(location=[[mid, 0.0], [float(req.L), 0.0]])
    ss.add_truss_element(location=[[0.0, 0.0], [mid, h]])
    ss.add_truss_element(location=[[float(req.L), 0.0], [mid, h]])
    ss.add_truss_element(location=[[mid, 0.0], [mid, h]])

    ss.add_support_hinged(node_id=1)
    ss.add_support_roll(node_id=3)

    if req.P_topo != 0 or req.H_topo != 0:
        ss.point_load(node_id=4, Fx=float(req.H_topo), Fy=-abs(req.P_topo))
    if req.P_base_b != 0:
        ss.point_load(node_id=2, Fy=-abs(req.P_base_b))

    ss.solve()

    nomes = {1: "AB", 2: "BC", 3: "AD", 4: "CD", 5: "BD"}
    barras = []
    for el_id in range(1, 6):
        res = ss.get_element_results(element_id=el_id)
        N_val = round(float(res["axial"][0]), 3)
        barras.append({
            "elemento": el_id,
            "barra": nomes[el_id],
            "N_kN": N_val,
            "tipo": "Tração (+)" if N_val > 1e-3 else ("Compressão (−)" if N_val < -1e-3 else "Nula (0)"),
        })

    return {
        "status": "ok",
        "tipo": "trelica",
        "reacoes": _extrair_reacoes(ss, [1, 3]),
        "barras": barras,
    }


@router.post("/calcular/apoio-elastico")
def calcular_apoio_elastico(req: ApoioElasticoRequest):
    if not (0 < req.x_mola < req.L) or req.k_mola <= 0:
        raise HTTPException(status_code=400, detail="Use 0 < x_mola < L e k_mola > 0.")

    ss = SystemElements(EI=req.EI)
    xs = sorted(set([0.0, float(req.x_mola), float(req.L)]))
    for i in range(len(xs) - 1):
        ss.add_element(location=[[xs[i], 0], [xs[i + 1], 0]])

    nid_a = 1
    nid_m = xs.index(float(req.x_mola)) + 1
    nid_b = len(xs)

    ss.add_support_hinged(node_id=nid_a)
    ss.add_support_roll(node_id=nid_b)
    ss.add_support_spring(node_id=nid_m, translation=2, k=float(req.k_mola))

    if req.q != 0:
        for el_id in range(1, len(xs)):
            ss.q_load(q=-abs(req.q), element_id=el_id)

    ss.solve()
    disp_m = ss.get_node_displacements(node_id=nid_m)
    uy_m = float(disp_m.get("uy", 0.0))
    f_mola = abs(uy_m) * float(req.k_mola)

    return {
        "status": "ok",
        "tipo": "apoio_elastico",
        "x_mola": req.x_mola,
        "deslocamento_mola_m": round(uy_m, 6),
        "forca_mola_kN": round(f_mola, 3),
        "reacoes": _extrair_reacoes(ss, [nid_a, nid_b]),
        "resumo_trechos": _extrair_resumo_trechos(ss, len(xs) - 1),
    }


# Monta tanto em /api (Vercel) quanto na raiz (uso local com uvicorn)
app.include_router(router, prefix="/api")
app.include_router(router)

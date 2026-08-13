from typing import Any, Dict

from gymnasium import Wrapper


class EnvParamsWrapper(Wrapper):
    """
    Описание параметров сред mujoco:

    gravity - гравитация, описывается вектором из 3х значение (x, y, z)
    viscosity - коэффициент вязкости среды, в которой находится объект
    wind - направление ветра, вектор из 3х значений (x, y, z)
    density - плотность материала

    body_mass - масса различных объектов
    geom_size - размеры различных объектов
    jnt_range - амплитуда изменения различных соединений [min, max]
    jnt_stiffness - сопротивляемость различных соединений (чем больше, тем тяжелее сгибать)

    4 вышеперечисленных параметра - это массивы, где каждый элемент отвечает за
    свой объект. (geom_size - массив массивов, в каждом массиве размеры объекта).
    Далее следует описание какой элемент массива за какую часть отвечает для каждой среды:

    -------------------Ant-------------------
    body_mass/geom_size:
    0 - пол (не трогать)
    1 - тело (шарик)
    2 - соединение1
    3 - плечо1
    4 - предплечье1
    5 - соединение2
    6 - плечо2
    7 - предплечье2
    8 - соединение3
    9 - плечо3
    10 - предплечье3
    11 - соединение4
    12 - плечо4
    13 - предплечье4

    joint:
    0 - что-то, не трогать
    1 - соединение1-пплечо1
    2 - плечо1-предпплечье1
    3 - соединение2-плечо2
    4 - плечо2-предплечье2
    5 - соединение3-плечо3
    6 - плечо3-предплечье3
    7 - соединение4-плечо4
    8 - плечо4-предплечье4

    -------------------HalfCheetah-------------------
    body_mass:
    0 - туловище
    1 - голова
    2 - бедро
    3 - голень
    4 - стопа
    5 - плечо
    6 - предплечье
    7 - кисть
    geom_size:
    0 - пол
    1 - туловище
    2 - голова
    3 - бедро
    4 - голень
    5 - стопа
    6 - плечо
    7 - предплечье
    8 - кисть

    joint:
    0, 1, 2 - ничего не меняет
    3 - туловище-бедро
    4 - бедро-голень
    5 - голень-стопа
    6 - туловище-плечо
    7 - плечо-предплечье
    8 - предплечье-кисть

    -------------------Hopper-------------------
    body_mass/geom_size:
    0 - пол
    1 - бедро_верх
    2 - бедро_низ
    3 - голень
    4 - стопа

    joint:
    0, 1, 2 - ничего не меняет
    3 - бедро_верх-бедро_низ
    4 - бедро_низ-голень
    5 - голень-стопа

    -------------------Humanoid/HumanoidStandup-------------------
    body_mass:
    0 - что-то
    1 - туловище верх
    2 - туловище низ
    3 - таз
    4 - правое бедро
    5 - правая голень
    6 - правая ступня
    7 - лево бедро
    8 - лев голень
    9 - лев ступня
    10 - прав плеч
    11 - прав предпл
    12 - лев плеч
    13 - лев предпл
    geom_size:
    0 - пол
    1 - грудь
    2 - голова
    3 - туловище верх
    4 - туловище низ
    5 - таз
    6 - правое бедро
    7 - правая голень
    8 - правая ступня
    9 - левое бедро
    10 - левая голень
    11 - левая ступня
    12 - правое плечо
    13 - правое предплечье
    14 - правая кисть
    15 - левое плечо
    16 - левое предплечье
    17 - левая кисть

    joint:
    0 - что-то
    1 - тулверх-тулних кручение парал полу
    2 - тулверх-тулних кручивание перп телу
    3 - тулниз-таз круч парал телу
    4 - таз-правбедро парал телу
    5 - таз-правбедро кручение
    6 - таз-правбедро перп телу
    7 - правбедро-правголень
    8 - таз-левбедро парал телу
    9 - таз-левбедро кручение
    10 - таз-левбедро перп телу
    11 - левбедро-левголень
    12 - грудь-правплеч парал телу
    13 - грудь-правплеч перп телу
    14 - правплеч-превпредплеч
    15 -грудь-левплеч парал телу
    16 -грудь-левплеч перп телу
    17 -левплеч-левпредплеч

    -------------------InvertedDoublePendulum-------------------
    body_mass:
    0 - балка
    1 - тело
    2 - палка 1 (у тела)
    3 - палка 2
    geom_size:
    0 - фон
    1 - балка
    2 - тело
    3 - палка 1 (у тела)
    4 - палка 2

    joint:
    0 - движ по палке
    1, 2 - что-то, ничего не меняет

    -------------------InvertedPendulum-------------------
    body_mass/geom_size:
    0 - балка
    1 - тело
    2 - палка у тела

    joint:
    0 - амплитуда тела
    1 - палка-тело

    -------------------Pusher-------------------
    body:
    0 - мир
    1 - туловище
    2 - крепление руки
    3 - плечевой сустав
    4 - плечо
    5 - локоть
    6 - палка внутри предплечья
    7 - предплечье
    8 - какая-то палка в кисти
    9 - кисть
    10 - пальцы
    11 - шайба
    12 - цель
    geom_size:
    0 - стол
    1 - левый глаз
    2 - правый глаз
    3 - левое глазное яблоко
    4 - правое глазное яблоко
    5 - туловище
    6 - крепление руки
    7 - плечевой сустав
    8 - плечо
    9 - локоть
    10 - палка внутри предплечья
    11 - предплечье
    12 - какая-то палка в кисти
    13 - кисть
    14 - палец правый
    15 - палец левый
    16 - конец правого пальца
    17 - конец левого пальца
    18 - шайба
    19 - цель красная

    joint:
    0 - кручение туловища
    1 - туловище-плечевой сустав
    2 - кручение плеча вокруг оси руки
    3 - плечо-предплечье
    4 - кручение предплечья вокруг оси руки
    5 - кручение кисти перп оси руки
    6 - кручение кисти вокруг оси руки
    7 - размер области шайбы y
    8 - размер области шайбы x
    9 - размер области цели y
    10 - размер области цели x
    -------------------Reacher-------------------
    body_mass:
    0 - центр
    1 - плечо
    2 - предплечье
    3 - кисть
    4 - цель
    geom_size:
    0 - пол
    1 - нижняя балка
    2 - правая балка
    3 - верхняя балка
    4 - левая балка
    5 - центр
    6 - плечо
    7 - предплечье
    8 - кисть
    9 - цель

    joint:
    0 - что-то
    1 - плечо-предплечье
    2 - x огр на цель двигается в начале и сваливается в центр
    3 - y огр на цель двигается в начале и сваливается в центр

    -------------------Swimmer-------------------
    body_mass/geom_size:
    0 - пол
    1 - голова
    2 - тело
    3 - хвост

    joint:
    0, 1, 2 - что-то
    3 - голова-тело
    4 - тело-хвост

    -------------------Walker2d-------------------
    body_mass/geom_size:
    0 - пол
    1 - тело
    2 - желтое бедро
    3 - желтая голень
    4 - желтая стопа
    5 - розовое бедро
    6 - розовое голень
    7 - розовая стопа

    joint:
    0, 1, 2 - что-то
    3 - тело-желтое бедро
    4 - желтое бедро-желтая голень
    5 - желтая голень-желтая стопа
    6 - тело-розовое бедро
    7 - розовое бедро-розовая голень
    8 - розовая голень-розовая стопа
    """
    def __init__(self, env):
        super().__init__(env)
        self.default_params = self.get_params()

    def get_params(self):
        """Get dict of parameters for environment"""
        env_params = {}
        env_params["gravity"] = self.env.unwrapped.model.opt.gravity
        env_params["viscosity"] = self.env.unwrapped.model.opt.viscosity
        env_params["wind"] = self.env.unwrapped.model.opt.wind
        env_params["density"] = self.env.unwrapped.model.opt.density

        env_params["body_mass"] = self.env.unwrapped.model.body_mass
        env_params["geom_size"] = self.env.unwrapped.model.geom_size
        env_params["jnt_stiffness"] = self.env.unwrapped.model.jnt_stiffness
        env_params["jnt_range"] = self.env.unwrapped.model.jnt_range
        return env_params

    def apply_params(self, params: Dict[str, Any]):
        """Apply parameters to environment"""
        if "gravity" in params:
            self.env.unwrapped.model.opt.gravity[:] = params["gravity"]
        if "viscosity" in params:
            self.env.unwrapped.model.opt.viscosity = params["viscosity"]
        if "wind" in params:
            self.env.unwrapped.model.opt.wind[:] = params["wind"]
        if "density" in params:
            self.env.unwrapped.model.opt.density = params["density"]

        if "body_mass" in params:
            self.env.unwrapped.model.body_mass[:] = params["body_mass"]
        if "geom_size" in params:
            self.env.unwrapped.model.geom_size[:] = params["geom_size"]
        if "jnt_stiffness" in params:
            self.env.unwrapped.model.jnt_stiffness[:] = params["jnt_stiffness"]
        if "jnt_range" in params:
            self.env.unwrapped.model.jnt_range[:] = params["jnt_range"]

    def geom_decoder(self):
        """Get dict elem_num->geom_name"""
        res = {}
        names = self.env.unwrapped.model.names
        geom_addr = self.env.unwrapped.model.name_geomadr
        for i in range(geom_addr.shape[0]):
            name_addr = geom_addr[i]
            name = names[name_addr:].decode('UTF-8').split('\x00')[0]
            res[i] = name
        return res

    def body_decoder(self):
        """Get dict elem_num->body_name"""
        res = {}
        names = self.env.unwrapped.model.names
        bodyadr = self.env.unwrapped.model.name_bodyadr
        for i in range(bodyadr.shape[0]):
            name_addr = bodyadr[i]
            name = names[name_addr:].decode('UTF-8').split('\x00')[0]
            res[i] = name
        return res

    def jnt_decoder(self):
        """Get dict elem_num->joint_name"""
        res = {}
        names = self.env.unwrapped.model.names
        jntadr = self.env.unwrapped.model.name_jntadr
        for i in range(jntadr.shape[0]):
            name_addr = jntadr[i]
            name = names[name_addr:].decode('UTF-8').split('\x00')[0]
            res[i] = name
        return res

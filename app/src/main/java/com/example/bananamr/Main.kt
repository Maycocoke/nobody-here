package com.example.bananamr

import androidx.compose.ui.unit.dp
import com.example.bananamr.content.BANANA_STAGE_ID
import com.example.bananamr.content.BANANA_STAGE_PANEL_ID
import com.example.bananamr.content.BananaSpatialStage
import com.example.bananamr.content.ControlPanelWindow
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.foundation.dsl.DefaultWindowContainer
import com.pico.spatial.ui.foundation.dsl.Form
import com.pico.spatial.ui.foundation.dsl.SpatialAppScope
import com.pico.spatial.ui.foundation.dsl.Stage
import com.pico.spatial.ui.foundation.dsl.WindowContainer
import com.pico.spatial.ui.foundation.dsl.WindowContainerSize
import com.pico.spatial.ui.foundation.dsl.WorldScale
import com.pico.spatial.ui.platform.resize.CaptionBarType
import com.pico.spatial.ui.platform.resize.ContainerResizeType

fun mainApp(scope: SpatialAppScope) =
    with(scope) {
        DefaultWindowContainer {
            PicoTheme {
                ControlPanelWindow(inStage = false)
            }
        }

        WindowContainer(
            BANANA_STAGE_PANEL_ID,
            form = Form.Planar,
            properties = {
                defaultSize = WindowContainerSize(width = 780.dp, height = 700.dp)
                worldScale = WorldScale.Fixed
                resizeType = ContainerResizeType.ContentMinSize
                defaultCaptionBarType = CaptionBarType.Default
                enableMaterialBackground = true
            },
        ) {
            PicoTheme {
                ControlPanelWindow(inStage = true)
            }
        }

        Stage(id = BANANA_STAGE_ID) {
            PicoTheme {
                BananaSpatialStage()
            }
        }
    }

; Windows installer for the MetaHuman for Blender extension.
; Build with installer\build_installers.ps1, which passes the version and the extension zip:
;   ISCC.exe /DAppVersion=1.0.0 /DExtensionZip=<path to mfb-1.0.0.zip> /O<output dir> MetaHumanForBlender.iss
; Needs Inno Setup 6.7 or newer (dark style with a background image).
;
; The installer finds the Blender 4.2+ versions on this PC, lets the user pick which ones to
; install into, and runs each Blender's own extension installer:
;   blender.exe --command extension install-file -r user_default --enable <zip>
; The uninstaller runs "extension remove" in the same Blender versions.
;
; The wizard has three steps, drawn on a dark background with the helix artwork (art\, made by
; render_hero.py and make_background.py):
;   1. Choose Blender (the Blender versions found), or Find Blender (pick a blender.exe) when none was found
;   2. Installing
;   3. Done

#if VER < EncodeVer(6, 7, 0)
  #error Needs Inno Setup 6.7 or newer
#endif
#ifndef AppVersion
  #error Pass /DAppVersion=x.y.z
#endif
#ifndef ExtensionZip
  #error Pass /DExtensionZip=<path to the extension zip>
#endif

#define AppName "MetaHuman for Blender"
#define ExtensionId "mfb"

[Setup]
AppId={{65D9A118-0B2C-4687-BCB2-721BED592FED}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Ken van Riel
AppPublisherURL=https://github.com/Mesh-Wrights/MetaHumanForBlender
AppSupportURL=https://github.com/Mesh-Wrights/MetaHumanForBlender/issues
AppUpdatesURL=https://github.com/Mesh-Wrights/MetaHumanForBlender/releases
DefaultDirName={localappdata}\{#AppName}
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
OutputBaseFilename=MetaHuman-for-Blender-{#AppVersion}-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern dark hidebevels includetitlebar
WizardBackColor=#0e0e10
WizardBackImageFile=art\background-100.png,art\background-150.png,art\background-200.png
WizardImageFile=
WizardSmallImageFile=
SetupIconFile=art\setup.ico
UninstallDisplayName={#AppName}
UninstallDisplayIcon={uninstallexe}
SetupLogging=yes

[Messages]
SetupWindowTitle=Install %1
ButtonFinish=&Close

[Files]
Source: "{#ExtensionZip}"; DestDir: "{app}"; DestName: "{#ExtensionId}-{#AppVersion}.zip"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion

[UninstallDelete]
Type: files; Name: "{app}\blender_paths.txt"

[Code]
const
  ColTitle = '#f7f5f2';
  ColText = '#b9b5af';
  ColAccent = '#f0903c';
  ColTrack = '#2a2a2e';
  ColBack = '#0e0e10';  { WizardBackColor }
  Margin = 32;          { left edge of the text, in logical pixels }
  TextWidth = 290;      { the text stays left of the artwork }
  GWL_WNDPROC = -4;
  WM_LBUTTONDOWN = $0201;
  WM_NCLBUTTONDOWN = $00A1;
  HTCAPTION = 2;

var
  ChoosePage, FindPage: TWizardPage;
  BlenderList: TNewCheckListBox;
  AddLink: TNewStaticText;
  BlenderPaths: TStringList;
  OtherEdit: TNewEdit;
  InstallStatus, DoneText: TNewStaticText;
  ProgressFill: TPanel;
  ProgressWidth: Integer;
  Installed, InstalledNames: TStringList;
  CloseButton: TNewButton;
  OpenOnFinish: Boolean;
  DragWnds: array of HWND;
  DragProcs: array of LongWord;
  DragCallback: LongWord;

function SetWindowLong(Wnd: HWND; Index: Integer; NewLong: LongWord): LongWord;
  external 'SetWindowLongW@user32.dll stdcall';
function GetWindowLong(Wnd: HWND; Index: Integer): LongWord;
  external 'GetWindowLongW@user32.dll stdcall';
function CallWindowProc(PrevProc: LongWord; Wnd: HWND; Msg: Cardinal; WParam, LParam: LongWord): LongWord;
  external 'CallWindowProcW@user32.dll stdcall';
function ReleaseCapture: BOOL;
  external 'ReleaseCapture@user32.dll stdcall';
function DwmSetWindowAttribute(Wnd: HWND; Attr: Cardinal; var Value: Integer; Size: Cardinal): Integer;
  external 'DwmSetWindowAttribute@dwmapi.dll stdcall delayload';

{ ---- a window without the Windows frame ----------------------------------- }

{ Pressing the mouse on the background of a page moves the window, as the title bar would. }
function DragWndProc(Wnd: HWND; Msg: Cardinal; WParam, LParam: LongWord): LongWord;
var
  I: Integer;
  Prev: LongWord;
begin
  if Msg = WM_LBUTTONDOWN then
  begin
    ReleaseCapture;
    SendMessage(WizardForm.Handle, WM_NCLBUTTONDOWN, HTCAPTION, 0);
    Result := 0;
    Exit;
  end;
  Prev := 0;
  for I := 0 to GetArrayLength(DragWnds) - 1 do
    if DragWnds[I] = Wnd then
      Prev := DragProcs[I];
  Result := CallWindowProc(Prev, Wnd, Msg, WParam, LParam);
end;

procedure MakeDraggable(Control: TWinControl);
var
  N: Integer;
begin
  N := GetArrayLength(DragWnds);
  SetArrayLength(DragWnds, N + 1);
  SetArrayLength(DragProcs, N + 1);
  DragWnds[N] := Control.Handle;
  DragProcs[N] := GetWindowLong(Control.Handle, GWL_WNDPROC);
  SetWindowLong(Control.Handle, GWL_WNDPROC, DragCallback);
end;

procedure FinishWithoutBlender(Sender: TObject); forward;

procedure CloseClick(Sender: TObject);
begin
  if WizardForm.CurPageID = wpFinished then
    FinishWithoutBlender(Sender)
  else
    WizardForm.Close;
end;

procedure Frameless;
var
  Round: Integer;
begin
  WizardForm.BorderStyle := bsNone;
  { Windows 11 rounds the corners of a window with a frame; ask for the same without one }
  Round := 2;
  try
    DwmSetWindowAttribute(WizardForm.Handle, 33, Round, 4);
  except
  end;
  DragCallback := CreateCallback(@DragWndProc);
  MakeDraggable(WizardForm);
  MakeDraggable(WizardForm.OuterNotebook);
  MakeDraggable(WizardForm.InnerNotebook);
  MakeDraggable(WizardForm.InnerPage);
  MakeDraggable(WizardForm.InstallingPage);
  MakeDraggable(WizardForm.FinishedPage);
end;

{ ---- look ---------------------------------------------------------------- }

function MakeText(Parent: TWinControl; Top: Integer; const Text: String; Size: Integer;
  const FontName, Color: String): TNewStaticText;
begin
  Result := TNewStaticText.Create(WizardForm);
  Result.AutoSize := False;
  Result.WordWrap := True;
  Result.Left := ScaleX(Margin);
  Result.Top := Top;
  Result.Width := ScaleX(TextWidth);
  Result.StyleElements := Result.StyleElements - [seFont];
  Result.Font.Name := FontName;
  Result.Font.Size := Size;
  Result.Font.Color := StrToColor(Color);
  Result.Caption := Text;
  Result.Parent := Parent;
  Result.AdjustHeight;
end;

{ The step, title and description at the top of a page. Returns the y where the page's own controls go. }
function AddHeading(Parent: TWinControl; Step: Integer; const Title, Description: String): Integer;
var
  T: TNewStaticText;
begin
  { the close button, in place of the Windows frame's }
  T := TNewStaticText.Create(WizardForm);
  T.Caption := #$2715;
  T.StyleElements := T.StyleElements - [seFont];
  T.Font.Name := 'Segoe UI Symbol';
  T.Font.Size := 12;
  T.Font.Color := StrToColor(ColTitle);
  T.Cursor := crHand;
  T.OnClick := @CloseClick;
  T.Parent := Parent;
  T.Left := WizardForm.ClientWidth - ScaleX(22) - T.Width;
  T.Top := ScaleY(18);
  T := MakeText(Parent, ScaleY(84), 'STEP ' + IntToStr(Step) + ' OF 3', 8, 'Segoe UI Semibold', ColAccent);
  T := MakeText(Parent, T.Top + T.Height + ScaleY(2), Title, 20, 'Segoe UI Semibold', ColTitle);
  T := MakeText(Parent, T.Top + T.Height + ScaleY(6), Description, 9, 'Segoe UI', ColText);
  Result := T.Top + T.Height + ScaleY(18);
end;

function MakePanel(Parent: TWinControl; Left, Top, Width, Height: Integer; const Color: String): TPanel;
begin
  Result := TPanel.Create(WizardForm);
  Result.SetBounds(Left, Top, Width, Height);
  Result.BevelOuter := bvNone;
  Result.ParentBackground := False;
  Result.StyleElements := Result.StyleElements - [seClient];
  Result.Color := StrToColor(Color);
  Result.Parent := Parent;
end;

{ ---- finding Blender ---------------------------------------------------- }

{ The list is as tall as its items (up to four, then it scrolls), with the add link below it. }
procedure LayoutChoosePage;
var
  Rows: Integer;
begin
  Rows := BlenderPaths.Count;
  if Rows < 1 then
    Rows := 1;
  if Rows > 4 then
    Rows := 4;
  BlenderList.Height := Rows * BlenderList.MinItemHeight + ScaleY(4);
  AddLink.Top := BlenderList.Top + BlenderList.Height + ScaleY(10);
end;

{ "5.3.0" from blender.exe's file version (5.3.0.0), or '' when it has none }
function ExeVersion(const Exe: String): String;
begin
  if not GetVersionNumbersString(Exe, Result) then
    Result := ''
  else if Copy(Result, Length(Result) - 1, 2) = '.0' then
    Result := Copy(Result, 1, Length(Result) - 2);
  if Result = '0.0.0' then
    Result := '';
end;

procedure AddBlender(const Exe: String; Version: String);
var
  I: Integer;
begin
  if (Exe = '') or not FileExists(Exe) then
    Exit;
  for I := 0 to BlenderPaths.Count - 1 do
    if CompareText(BlenderPaths[I], Exe) = 0 then
    begin
      BlenderList.Checked[I] := True;
      Exit;
    end;
  if Version = '' then
    Version := ExeVersion(Exe);
  BlenderPaths.Add(Exe);
  BlenderList.AddCheckBox(Trim('Blender ' + Version),
    MinimizePathName(ExtractFileDir(Exe), BlenderList.Font, ScaleX(160)), 0, True, True, False, False, nil);
  LayoutChoosePage;
end;

procedure ScanUninstallKeys(RootKey: Integer; const Path: String);
var
  Names: TArrayOfString;
  I: Integer;
  Key, DisplayName, Location, Version: String;
begin
  if not RegGetSubkeyNames(RootKey, Path, Names) then
    Exit;
  for I := 0 to GetArrayLength(Names) - 1 do
  begin
    Key := Path + '\' + Names[I];
    if RegQueryStringValue(RootKey, Key, 'DisplayName', DisplayName) and
       (Pos('blender', Lowercase(DisplayName)) = 1) and
       RegQueryStringValue(RootKey, Key, 'InstallLocation', Location) then
    begin
      if not RegQueryStringValue(RootKey, Key, 'DisplayVersion', Version) then
        Version := '';
      AddBlender(AddBackslash(Location) + 'blender.exe', Version);
    end;
  end;
end;

procedure ScanFolder(const Dir: String);
var
  Rec: TFindRec;
begin
  if FindFirst(AddBackslash(Dir) + '*', Rec) then
  try
    repeat
      if (Rec.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0) and (Rec.Name <> '.') and (Rec.Name <> '..') then
        AddBlender(AddBackslash(Dir) + Rec.Name + '\blender.exe', '');
    until not FindNext(Rec);
  finally
    FindClose(Rec);
  end;
end;

procedure FindBlenders;
var
  Uninst: String;
begin
  Uninst := 'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall';
  ScanUninstallKeys(HKLM64, Uninst);
  ScanUninstallKeys(HKLM32, Uninst);
  ScanUninstallKeys(HKCU, Uninst);
  ScanFolder(ExpandConstant('{commonpf64}\Blender Foundation'));
  ScanFolder(ExpandConstant('{localappdata}\Programs\Blender Foundation'));
  AddBlender(ExpandConstant('{commonpf32}\Steam\steamapps\common\Blender\blender.exe'), '');
end;

function PickBlender(var Exe: String): Boolean;
begin
  Result := GetOpenFileName('Pick blender.exe', Exe, '', 'Blender (blender.exe)|blender.exe', 'exe');
end;

procedure AddOtherClick(Sender: TObject);
var
  Exe: String;
begin
  if PickBlender(Exe) then
    AddBlender(Exe, '');
end;

procedure BrowseClick(Sender: TObject);
var
  Exe: String;
begin
  Exe := OtherEdit.Text;
  if PickBlender(Exe) then
    OtherEdit.Text := Exe;
end;

{ ---- Blender must be closed --------------------------------------------- }

function BlenderRunning: Boolean;
var
  Code: Integer;
begin
  Result := Exec(ExpandConstant('{cmd}'), '/c tasklist /FI "IMAGENAME eq blender.exe" | find /I "blender.exe" >nul',
                 '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

function WaitForBlenderToClose: Boolean;
begin
  Result := True;
  while BlenderRunning do
    if SuppressibleMsgBox('Blender is running. Close every Blender window, then click Retry.' + #13#10#13#10 +
                          'Blender would otherwise overwrite the change to its preferences when it quits.',
                          mbError, MB_RETRYCANCEL, IDCANCEL) = IDCANCEL then
    begin
      Result := False;
      Exit;
    end;
end;

{ ---- wizard -------------------------------------------------------------- }

procedure CreateChoosePage;
var
  Y: Integer;
begin
  ChoosePage := CreateCustomPage(wpWelcome, 'Choose Blender', '');
  Y := AddHeading(ChoosePage.Surface, 1, 'Choose Blender',
    '{#AppName} goes into each Blender you tick. It needs Blender 4.2 or newer.');
  BlenderList := TNewCheckListBox.Create(ChoosePage);
  BlenderList.SetBounds(ScaleX(Margin - 4), Y, ScaleX(TextWidth + 30), ScaleY(110));
  BlenderList.Flat := True;
  BlenderList.BorderStyle := bsNone;
  BlenderList.StyleElements := BlenderList.StyleElements - [seClient, seFont];
  BlenderList.Color := StrToColor(ColBack);
  BlenderList.Font.Color := StrToColor(ColTitle);
  BlenderList.MinItemHeight := ScaleY(26);
  BlenderList.Parent := ChoosePage.Surface;
  AddLink := MakeText(ChoosePage.Surface, 0, '+  Add a Blender that is not listed', 9, 'Segoe UI Semibold', ColAccent);
  AddLink.AutoSize := True;
  AddLink.Cursor := crHand;
  AddLink.OnClick := @AddOtherClick;
end;

procedure CreateFindPage;
var
  Y: Integer;
  Browse: TNewButton;
begin
  FindPage := CreateCustomPage(ChoosePage.ID, 'Find Blender', '');
  Y := AddHeading(FindPage.Surface, 1, 'Find Blender',
    'No Blender was found on this PC. For a portable or unpacked Blender (4.2 or newer), pick its blender.exe.');
  OtherEdit := TNewEdit.Create(FindPage);
  OtherEdit.SetBounds(ScaleX(Margin), Y, ScaleX(TextWidth - 90), ScaleY(25));
  OtherEdit.Parent := FindPage.Surface;
  Browse := TNewButton.Create(FindPage);
  Browse.SetBounds(OtherEdit.Left + OtherEdit.Width + ScaleX(8), Y - ScaleY(1), ScaleX(82), ScaleY(27));
  Browse.Caption := 'Browse...';
  Browse.OnClick := @BrowseClick;
  Browse.Parent := FindPage.Surface;
end;

procedure StyleInstallingPage;
var
  Page: TNewNotebookPage;
  Y: Integer;
begin
  Page := WizardForm.InstallingPage;
  WizardForm.StatusLabel.Visible := False;
  WizardForm.FilenameLabel.Visible := False;
  WizardForm.ProgressGauge.Visible := False;
  Y := AddHeading(Page, 2, 'Installing', 'Adding {#AppName} {#AppVersion} to Blender. This takes a few seconds per Blender.');
  InstallStatus := MakeText(Page, Y, 'Copying files...', 9, 'Segoe UI', ColTitle);
  ProgressWidth := Page.ClientWidth - ScaleX(2 * Margin);
  MakePanel(Page, ScaleX(Margin), InstallStatus.Top + InstallStatus.Height + ScaleY(10), ProgressWidth, ScaleY(4), ColTrack);
  ProgressFill := MakePanel(Page, ScaleX(Margin), InstallStatus.Top + InstallStatus.Height + ScaleY(10), 0, ScaleY(4), ColAccent);
end;

{ On the last page the Finish button reads "Open Blender 5.3.0" (NextButtonClick starts it), and
  this Close button finishes without starting Blender. }
procedure FinishWithoutBlender(Sender: TObject);
begin
  OpenOnFinish := False;
  WizardForm.NextButton.OnClick(WizardForm.NextButton);
end;

procedure StyleFinishedPage;
var
  Page: TNewNotebookPage;
begin
  Page := WizardForm.FinishedPage;
  WizardForm.WizardBitmapImage2.Visible := False;
  WizardForm.FinishedHeadingLabel.Visible := False;
  WizardForm.FinishedLabel.Visible := False;
  CloseButton := TNewButton.Create(WizardForm);
  CloseButton.Visible := False;
  CloseButton.Caption := SetupMessage(msgButtonFinish);
  CloseButton.OnClick := @FinishWithoutBlender;
  CloseButton.Parent := WizardForm;
  DoneText := MakeText(Page, AddHeading(Page, 3, 'Ready in Blender', 'Open Blender and find {#AppName} in the MetaHuman menu in the top bar.'),
    '', 9, 'Segoe UI', ColTitle);
end;

procedure SetProgress(Fraction: Extended);
begin
  ProgressFill.Width := Round(ProgressWidth * Fraction);
end;

procedure InitializeWizard;
begin
  BlenderPaths := TStringList.Create;
  Installed := TStringList.Create;
  InstalledNames := TStringList.Create;
  Frameless;
  { the pages fill the window: no header strip above them }
  WizardForm.MainPanel.Visible := False;
  WizardForm.InnerNotebook.SetBounds(0, 0, WizardForm.InnerPage.ClientWidth, WizardForm.InnerPage.ClientHeight);
  CreateChoosePage;
  CreateFindPage;
  StyleInstallingPage;
  StyleFinishedPage;
  MakeDraggable(ChoosePage.Surface);
  MakeDraggable(FindPage.Surface);
  FindBlenders;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  { the Find page is only for a PC where no Blender was found }
  Result := ((PageID = ChoosePage.ID) and (BlenderPaths.Count = 0)) or
            ((PageID = FindPage.ID) and (BlenderPaths.Count > 0));
end;

procedure CurPageChanged(CurPageID: Integer);
var
  Gap: Integer;
begin
  if (CurPageID = ChoosePage.ID) or (CurPageID = FindPage.ID) then
    WizardForm.NextButton.Caption := SetupMessage(msgButtonInstall);
  if CurPageID = wpFinished then
  begin
    { Cancel is hidden on this page: keep the buttons against the right edge, as on the others }
    Gap := WizardForm.CancelButton.Left - WizardForm.NextButton.Left - WizardForm.NextButton.Width;
    if Installed.Count = 0 then
      WizardForm.NextButton.Left := WizardForm.CancelButton.Left + WizardForm.CancelButton.Width - WizardForm.NextButton.Width
    else
    begin
      { [Open Blender 5.3.0] [Close]: Open is the Finish button, so it stays the default (Enter) }
      OpenOnFinish := True;
      CloseButton.SetBounds(WizardForm.CancelButton.Left, WizardForm.CancelButton.Top,
        WizardForm.CancelButton.Width, WizardForm.CancelButton.Height);
      CloseButton.Visible := True;
      WizardForm.NextButton.Caption := 'Open ' + InstalledNames[0];
      WizardForm.NextButton.Width := WizardForm.CalculateButtonWidth([WizardForm.NextButton.Caption]);
      WizardForm.NextButton.Left := CloseButton.Left - Gap - WizardForm.NextButton.Width;
    end;
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  I: Integer;
  Any: Boolean;
begin
  Result := True;
  if (CurPageID = wpFinished) and OpenOnFinish then
  begin
    { start the first Blender it went into }
    if not ExecAsOriginalUser(Installed[0], '', ExtractFileDir(Installed[0]), SW_SHOWNORMAL, ewNoWait, I) then
      SuppressibleMsgBox('Blender could not be started: ' + SysErrorMessage(I), mbError, MB_OK, IDOK);
  end
  else if CurPageID = ChoosePage.ID then
  begin
    Any := False;
    for I := 0 to BlenderPaths.Count - 1 do
      Any := Any or BlenderList.Checked[I];
    if not Any then
    begin
      SuppressibleMsgBox('Tick at least one Blender.', mbError, MB_OK, IDOK);
      Result := False;
    end
    else
      Result := WaitForBlenderToClose;
  end
  else if CurPageID = FindPage.ID then
  begin
    if (Trim(OtherEdit.Text) = '') or not FileExists(Trim(OtherEdit.Text)) then
    begin
      SuppressibleMsgBox('Pick the blender.exe of the Blender to install into.', mbError, MB_OK, IDOK);
      Result := False;
    end
    else
      Result := WaitForBlenderToClose;
  end;
end;

procedure CurInstallProgressChanged(CurProgress, MaxProgress: Integer);
begin
  { copying the files is the first fifth; installing into each Blender is the rest }
  if MaxProgress > 0 then
    SetProgress(0.2 * CurProgress / MaxProgress);
end;

function RunBlender(const Exe, Params: String): Integer;
begin
  if not Exec(Exe, Params, ExtractFileDir(Exe), SW_HIDE, ewWaitUntilTerminated, Result) then
    Result := -1;
end;

function BlenderName(Index: Integer): String;
begin
  if Index < BlenderPaths.Count then
    Result := BlenderList.ItemCaption[Index]
  else
    Result := 'Blender';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  I, Code: Integer;
  Zip, Failed, Names: String;
  Chosen, ChosenNames: TStringList;
begin
  if CurStep <> ssPostInstall then
    Exit;
  Zip := ExpandConstant('{app}\{#ExtensionId}-{#AppVersion}.zip');
  Chosen := TStringList.Create;
  ChosenNames := TStringList.Create;
  try
    if BlenderPaths.Count > 0 then
    begin
      for I := 0 to BlenderPaths.Count - 1 do
        if BlenderList.Checked[I] then
        begin
          Chosen.Add(BlenderPaths[I]);
          ChosenNames.Add(BlenderName(I));
        end;
    end
    else
    begin
      Chosen.Add(Trim(OtherEdit.Text));
      ChosenNames.Add(Trim('Blender ' + ExeVersion(Trim(OtherEdit.Text))));
    end;
    Failed := '';
    Names := '';
    for I := 0 to Chosen.Count - 1 do
    begin
      InstallStatus.Caption := 'Installing into ' + ChosenNames[I] + '...';
      SetProgress(0.2 + 0.8 * I / Chosen.Count);
      Code := RunBlender(Chosen[I], '--command extension install-file -r user_default --enable "' + Zip + '"');
      Log(Format('%s: exit code %d', [Chosen[I], Code]));
      if Code = 0 then
      begin
        Installed.Add(Chosen[I]);
        InstalledNames.Add(ChosenNames[I]);
        if Names <> '' then
          Names := Names + ', ';
        Names := Names + ChosenNames[I];
      end
      else
        Failed := Failed + #13#10 + '  ' + ExtractFileDir(Chosen[I]);
    end;
    SetProgress(1);
    Installed.SaveToFile(ExpandConstant('{app}\blender_paths.txt'));
    if Names <> '' then
      DoneText.Caption := 'Installed into ' + Names + '.'
    else
      DoneText.Caption := 'Nothing was installed.';
    DoneText.AdjustHeight;
    if Failed <> '' then
      SuppressibleMsgBox('{#AppName} could not be installed into:' + Failed + #13#10#13#10 +
        'These need Blender 4.2 or newer. You can still install it there by hand: in Blender, ' +
        'Edit > Preferences > Get Extensions > Install from Disk, and pick' + #13#10 + Zip,
        mbError, MB_OK, IDOK);
  finally
    Chosen.Free;
    ChosenNames.Free;
  end;
end;

{ ---- uninstall ----------------------------------------------------------- }

function InitializeUninstall: Boolean;
begin
  Result := True;
  while BlenderRunning do
    if SuppressibleMsgBox('Blender is running. Close every Blender window, then click Retry.',
                          mbError, MB_RETRYCANCEL, IDCANCEL) = IDCANCEL then
    begin
      Result := False;
      Exit;
    end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Paths: TArrayOfString;
  I, Code: Integer;
begin
  if CurUninstallStep <> usUninstall then
    Exit;
  if not LoadStringsFromFile(ExpandConstant('{app}\blender_paths.txt'), Paths) then
    Exit;
  for I := 0 to GetArrayLength(Paths) - 1 do
    if FileExists(Paths[I]) then
    begin
      Code := RunBlender(Paths[I], '--command extension remove {#ExtensionId}');
      Log(Format('remove from %s: exit code %d', [Paths[I], Code]));
    end;
end;
